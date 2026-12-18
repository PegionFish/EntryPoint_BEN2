"""
BEN2 图像抠图 + 视频抠像 — EntryPoint adapter

上游：PramaLLC/BEN2（MIT，arXiv 2501.06230）https://github.com/PramaLLC/BEN2
权重：BEN2_Base.onnx（ONNX Runtime 多 EP：cuda / rocm / openvino / cpu，
providers 恒以 CPU 兜底收尾；openvino 时读 OPENVINO_DEVICE 注入 device_type）。

能力：
- matte        图像 alpha 抠图 → 透明 PNG（保留原分辨率）
- matte_video  视频抠像（实验性）→ 默认 mp4(纯色底合成)；webm(VP9+alpha) 需带 alpha 能力的 ffmpeg 构建

预处理/后处理对齐上游 onnx_run.py（HF PramaLLC/BEN2）：
  预处理：PIL RGB → resize 1024x1024（bilinear）→ ToTensor（/255，CHW，**无**
          ImageNet 归一化——与 birefnet 的关键差异）
  后处理：输出已是 alpha 概率（**不再 sigmoid**）→ min-max 归一 → uint8 →
          resize 回原尺寸 → putalpha
视频实现说明：上游 `BEN_Base.segment_video` 是 **torch 版类方法**（依赖
torch/torchvision/timm/einops + cv2 + 系统 ffmpeg），无法走 ONNX。本模块按其
算法（逐帧推理、无时序建模）用 ONNX 会话重写帧循环，**与 torch 路径的逐帧
一致性未实测**（见 README「未实测项」）。
"""

from __future__ import annotations

import asyncio
import io
import json
import logging
import os
import shutil
import subprocess
import tempfile
import time
import uuid
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np
import uvicorn
from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image

from ort_ep import ProviderSpec, provider_names, resolve_providers_from_env

# ---------------------------------------------------------------------------
# 环境变量（MODULE_SPEC §4 / ADAPTER_API §1.2-1.3）
# ---------------------------------------------------------------------------
EP_HOST: str = os.getenv("EP_HOST", "127.0.0.1")
EP_PORT: int = int(os.getenv("EP_PORT", "8902"))
EP_WORKSPACE: str = os.getenv("EP_WORKSPACE", os.path.join(os.getcwd(), "workspace"))
EP_MODULE_ID: str = os.getenv("EP_MODULE_ID", "ben2")
EP_MODEL_NAME: str = os.getenv("EP_MODEL_ID", os.getenv("EP_MODEL_NAME", "ben2-base"))
EP_MODEL_DIR: str = os.getenv("EP_MODEL_DIR", "")
EP_MODELS_ROOT: str = os.getenv("EP_MODELS_ROOT", "")
EP_DEVICE: str = os.getenv("EP_DEVICE", "cpu")
EP_DEVICE_INDEX: str = os.getenv("EP_DEVICE_INDEX", "0")
EP_BACKEND: str = os.getenv("EP_BACKEND", "cpu")
EP_LOG_LEVEL: str = os.getenv("EP_LOG_LEVEL", "INFO")

# 与 module.toml [[models]] 的 id → target_dir 约定对齐
MODEL_TARGET_DIRS: Dict[str, str] = {"ben2-base": "ben2-base"}
# 上游 HF 仓库内的官方文件名（sha256 见 module.toml）
MODEL_FILENAME = "BEN2_Base.onnx"

# 上游 onnx_run.py：transforms.Resize((1024, 1024))
INPUT_SIZE = (1024, 1024)

MAX_IMAGE_BYTES = 100 * 1024 * 1024
MAX_VIDEO_BYTES = 512 * 1024 * 1024

CAPABILITIES = [
    {
        "name": "matte",
        "input_type": "image",
        "output_type": "image",
        "params": {
            "model": {"type": "string", "default": ""},
        },
    },
    {
        "name": "matte_video",
        "input_type": "video",
        "output_type": "video",
        "params": {
            "model": {"type": "string", "default": ""},
            "output_format": {"type": "select", "options": ["webm", "mp4"], "default": "mp4"},
            "fps": {"type": "integer", "default": 0, "min": 0, "max": 120},
            "background_color": {"type": "string", "default": "#00FF00"},
            "video_codec": {
                "type": "select",
                "options": ["auto", "h264", "mpeg4"],
                "default": "auto",
            },
            "video_quality": {"type": "integer", "default": 0, "min": 0, "max": 100},
        },
    },
]

logging.basicConfig(
    level=getattr(logging, EP_LOG_LEVEL.upper(), logging.INFO),
    format="%(asctime)s [ben2-adapter] %(levelname)s %(message)s",
)
logger = logging.getLogger("ben2-adapter")

PROVIDERS: List[ProviderSpec] = resolve_providers_from_env()


class ModelLocalMissingError(RuntimeError):
    """请求的模型本地 ONNX 权重缺失：明确报错并给出获取指引（绝不静默联网）。"""


class InvalidInputError(ValueError):
    """输入文件无法解码 / 无有效帧（映射 INVALID_INPUT）。"""


class DependencyMissingError(RuntimeError):
    """运行期依赖缺失（cv2 / 系统 ffmpeg）。"""


class ModelSelectionError(ValueError):
    """params.model 指定了未知变体（→400 INVALID_PARAMS）。"""


# ---------------------------------------------------------------------------
# 模型解析与会话
# ---------------------------------------------------------------------------
def resolve_local_model_file(model_name: str) -> Optional[Path]:
    """解析 model_name 的本地 ONNX 文件路径。

    查找顺序：EP_MODELS_ROOT/<target_dir>/ → EP_MODEL_DIR/；
    目录内无约定名但恰有一个 *.onnx 时按手动放置宽容接受。

    未知变体（不在 MODEL_TARGET_DIRS 且不是激活 EP_MODEL_NAME）直接抛
    ModelSelectionError；EP_MODEL_DIR 仅在请求 id == EP_MODEL_ID（或 EP_MODEL_ID
    未注入）时作为候选，绝不静默回退到激活变体的权重。
    """
    if model_name not in MODEL_TARGET_DIRS and model_name != EP_MODEL_NAME:
        raise ModelSelectionError(
            f"未知的模型变体: {model_name!r}；可选: {', '.join(MODEL_TARGET_DIRS)}"
        )
    candidates: List[Path] = []
    target = MODEL_TARGET_DIRS.get(model_name)
    if target and EP_MODELS_ROOT:
        candidates.append(Path(EP_MODELS_ROOT) / target)
    if EP_MODEL_DIR and (model_name == EP_MODEL_NAME or not EP_MODEL_NAME):
        candidates.append(Path(EP_MODEL_DIR))
    for d in candidates:
        exact = d / MODEL_FILENAME
        if exact.is_file():
            return exact
        onnx_files = sorted(d.glob("*.onnx"))
        if len(onnx_files) == 1:
            return onnx_files[0]
    return None


def _sess_opts():
    """openvino 后端按 OV EP 官方建议关闭 ORT 图优化；其余走默认。"""
    if EP_BACKEND.strip().lower() != "openvino":
        return None
    try:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        return opts
    except Exception as exc:  # pragma: no cover - 防御路径
        logger.warning("SessionOptions unavailable, using defaults: %s", exc)
        return None


def _preload_cuda_dlls(ort) -> None:
    """CUDA/ROCm 后端下预加载 nvidia pip 包提供的 CUDA/cuDNN 动态库。

    onnxruntime-gpu wheel 不携带 CUDA 运行库与 cuDNN；自 ORT 1.21 起提供
    preload_dlls()，把 site-packages/nvidia/*/bin 纳入 DLL 搜索路径。不调用时
    CUDA EP 会在首个 Conv 报 "cuDNN is unavailable or disabled"（本机 2026-12-13
    实测：CUDA 13.3 + onnxruntime-gpu 1.32 + nvidia-cudnn-cu13 9.29）。
    其余后端（cpu/openvino）跳过，preload 失败仅告警不阻断（CPU EP 兜底）。
    """
    if EP_BACKEND.strip().lower() not in ("cuda", "rocm"):
        return
    preload = getattr(ort, "preload_dlls", None)
    if preload is None:
        logger.warning("onnxruntime 无 preload_dlls()，CUDA EP 可能回落 CPU")
        return
    try:
        preload()
        logger.info("已预加载 CUDA/cuDNN 动态库（onnxruntime.preload_dlls）")
    except Exception as exc:  # pragma: no cover - 防御路径
        logger.warning("preload_dlls 失败（CUDA EP 可能回落 CPU）: %s", exc)


_sessions: Dict[str, object] = {}
_effective_providers: List[str] = []


def _degradation() -> tuple:
    """按 ADAPTER_API §2.2 判定 EP 静默降级，返回 (degraded, degraded_reason)。

    会话尚未创建（懒加载）时实际挂载未知 → (False, "")，不谎报；
    会话创建后若请求的 EP 未全部挂载（ORT 静默回落 CPU）→ degraded=True，
    并列出缺失的 EP。
    """
    if not _sessions:
        return False, ""
    requested = provider_names(PROVIDERS)
    missing = [p for p in requested if p not in _effective_providers]
    if not missing:
        return False, ""
    return True, (
        f"requested EPs not active after session creation: {', '.join(missing)}; "
        f"effective={_effective_providers}"
    )


def _get_session(model_name: str):
    """懒加载 InferenceSession 并缓存（变体间切换无需重启进程）。"""
    global _effective_providers
    existing = _sessions.get(model_name)
    if existing is not None:
        return existing

    model_path = resolve_local_model_file(model_name)
    if model_path is None or not model_path.is_file():
        target = MODEL_TARGET_DIRS.get(model_name, f"ben2-{model_name}")
        expected_dir = (
            Path(EP_MODELS_ROOT) / target if EP_MODELS_ROOT else Path("<EP_MODELS_ROOT>") / target
        )
        raise ModelLocalMissingError(
            f"Local ONNX weights for model '{model_name}' not found: expected "
            f"{expected_dir / MODEL_FILENAME}. Download via the platform model manager "
            f"(module.toml [[models]] url source) or place the file manually; "
            f"upstream: https://huggingface.co/PramaLLC/BEN2 (MIT)."
        )

    logger.info(
        "Loading ONNX session: model=%s weights=%s providers=%s ...",
        model_name,
        model_path,
        provider_names(PROVIDERS),
    )
    t0 = time.time()
    try:
        import onnxruntime as ort

        _preload_cuda_dlls(ort)
        session = ort.InferenceSession(
            str(model_path),
            sess_options=_sess_opts(),
            providers=PROVIDERS,
        )
    except Exception as exc:
        logger.exception("Failed to load session: %s", exc)
        raise
    _sessions[model_name] = session
    _effective_providers = list(session.get_providers())
    logger.info(
        "Session loaded in %.1fs (active providers=%s)", time.time() - t0, _effective_providers
    )
    _degraded, _reason = _degradation()
    if _degraded:
        logger.warning(
            "EP 静默降级：%s（推理可能实际跑在 CPU 上，/info 的 device 字段不反映这一点）",
            _reason,
        )
    return session


# ---------------------------------------------------------------------------
# 预处理 / 推理（对齐上游 onnx_run.py）
# ---------------------------------------------------------------------------
def _preprocess(img: Image.Image) -> np.ndarray:
    """RGB → resize 1024x1024（bilinear）→ /255 → CHW → batch=1（无 mean/std 归一化）。"""
    im = img.convert("RGB").resize(INPUT_SIZE, Image.Resampling.BILINEAR)
    arr = np.asarray(im, dtype=np.float32) / 255.0
    return arr.transpose(2, 0, 1)[None, ...].astype(np.float32)


def _alpha_from_output(raw: np.ndarray) -> np.ndarray:
    """输出 logits/prob → 2D uint8 alpha。

    上游 onnx_run.py 对输出做 min-max 归一后 *255（**不** sigmoid）；此处同口径。
    """
    arr = np.squeeze(np.asarray(raw, dtype=np.float32))
    if arr.ndim == 3:  # [C, H, W] → [H, W]
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(f"Unexpected output shape after squeeze: {arr.shape}")
    lo, hi = float(arr.min()), float(arr.max())
    if hi - lo > 1e-8:
        arr = (arr - lo) / (hi - lo)
    else:
        arr = np.zeros_like(arr)
    return (np.clip(arr, 0.0, 1.0) * 255.0).round().astype(np.uint8)


def _matte_pil(img: Image.Image, session) -> Image.Image:
    """单张图推理 → 与原图同尺寸的 RGBA。"""
    x = _preprocess(img)
    input_name = session.get_inputs()[0].name
    out = session.run(None, {input_name: x})[0]
    alpha = _alpha_from_output(out)
    alpha_img = Image.fromarray(alpha, mode="L").resize(img.size, Image.Resampling.BILINEAR)
    rgba = img.convert("RGB")
    rgba.putalpha(alpha_img)
    return rgba


# ---------------------------------------------------------------------------
# 能力实现
# ---------------------------------------------------------------------------
def _execute_matte(
    input_path: Path,
    out_path: Path,
    params: dict,
    model_name: str,
    progress: Callable[[float, str], None],
) -> dict:
    session = _get_session(model_name)
    data = input_path.read_bytes()
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except Exception as exc:
        raise InvalidInputError(f"Cannot decode image: {exc}") from exc
    progress(0.1, "inference")
    rgba = _matte_pil(img, session)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rgba.save(out_path, format="PNG")
    progress(1.0, "done")
    return {
        "model": model_name,
        "width": rgba.size[0],
        "height": rgba.size[1],
        "output_size_bytes": out_path.stat().st_size,
    }


def _parse_hex_color(value: str) -> tuple:
    text = (value or "").strip().lstrip("#")
    if len(text) == 3:
        text = "".join(ch * 2 for ch in text)
    if len(text) != 6:
        raise ValueError(f"background_color must be #RRGGBB, got {value!r}")
    try:
        return tuple(int(text[i : i + 2], 16) for i in (0, 2, 4))
    except ValueError as exc:
        raise ValueError(f"background_color must be #RRGGBB, got {value!r}") from exc


def _probe_mp4_fourcc(fourcc: str, fps: float, size: tuple) -> bool:
    """探测某 fourcc 在当前 cv2/FFmpeg 构建下是否真能写出 mp4。

    `VideoWriter.isOpened()` 为真并不足以保证可用（部分构建能 open 但首帧
    编码即失败），故写一帧到临时文件并检查落盘字节数。探测文件用完即删。
    """
    import cv2

    probe_dir = tempfile.mkdtemp(prefix="ben2_probe_")
    probe_path = os.path.join(probe_dir, "probe_" + fourcc + ".mp4")
    try:
        writer = cv2.VideoWriter(
            probe_path, cv2.VideoWriter_fourcc(*fourcc), fps, size
        )
        if not writer.isOpened():
            return False
        writer.write(np.zeros((size[1], size[0], 3), dtype=np.uint8))
        writer.release()
        return os.path.isfile(probe_path) and os.path.getsize(probe_path) > 0
    except Exception:  # noqa: BLE001 - 探测失败一律视为该编码不可用
        return False
    finally:
        shutil.rmtree(probe_dir, ignore_errors=True)


def _open_mp4_writer(path: Path, fps: float, size: tuple, codec: str, quality: int):
    """按优先级打开 mp4 writer，返回 (writer, 实际 fourcc)。

    - `auto`（默认）：h264 优先（avc1 / h264 / H264），全部不可用时回退 mp4v；
    - `h264`：仅尝试 h264 家族，失败即报错（不静默降级）；
    - `mpeg4`：沿用旧行为（mp4v）。
    容器与像素格式语义不变：恒为 mp4 / yuv420p / **无 alpha**（纯色底合成）。
    """
    import cv2

    h264 = ["avc1", "h264", "H264"]
    if codec == "mpeg4":
        candidates = ["mp4v"]
    elif codec == "h264":
        candidates = h264
    else:
        candidates = h264 + ["mp4v"]

    for fourcc in candidates:
        if not _probe_mp4_fourcc(fourcc, fps, size):
            logger.warning("mp4 编码 %s 在当前 cv2 构建下不可用，尝试下一个", fourcc)
            continue
        writer = cv2.VideoWriter(
            str(path), cv2.VideoWriter_fourcc(*fourcc), fps, size
        )
        if not writer.isOpened():
            logger.warning("mp4 writer 以 %s 打开失败，尝试下一个", fourcc)
            writer.release()
            continue
        if quality > 0:
            prop = getattr(cv2, "VIDEOWRITER_PROP_QUALITY", None)
            if prop is not None:
                writer.set(prop, float(quality))
        return writer, fourcc

    raise DependencyMissingError(
        "no usable mp4 encoder for codec=" + repr(codec) + " (tried " + repr(candidates) + "); "
        "install an OpenCV build with H.264 support or use video_codec=mpeg4"
    )


def _execute_matte_video(
    input_path: Path,
    out_path: Path,
    params: dict,
    model_name: str,
    progress: Callable[[float, str], None],
) -> dict:
    """逐帧 ONNX 抠图 + 编码（上游 segment_video 的 ONNX 重写，实验性）。

    与上游差异（README 有完整说明）：
    - 帧流式处理，不在内存中缓存全部 RGBA 帧（上游 foregrounds 列表全量驻留）；
    - 不做音轨 mux（上游 mp4 分支 best-effort 合入原音轨）；
    - webm = ffmpeg libvpx-vp9 / yuva420p / -auto-alt-ref 0（带 alpha）；
      mp4 = cv2.VideoWriter，RGBA 合成到 background_color（**mp4 无 alpha**）。
    - mp4 编码器默认 `video_codec=auto`：优先 H.264（体积显著小于旧默认
      mp4v/MPEG-4 Part 2；实测 35s 1080p mp4v 输出 26.6MB），当前 cv2 构建
      不支持 H.264 时自动回退 mp4v。容器/像素格式/无 alpha 语义不变。
      `video_quality`（0=编码器默认）经 VIDEOWRITER_PROP_QUALITY 下发；
      cv2 不暴露 CRF，故无法提供精确 CRF 控制。
    """
    try:
        import cv2
    except Exception as exc:  # pragma: no cover - 依赖缺失路径
        raise DependencyMissingError(
            f"opencv (cv2) is required for matte_video: {exc}. "
            f"Install requirements*.txt of this module."
        ) from exc

    session = _get_session(model_name)

    fmt = str(params.get("output_format") or "mp4").strip().lower()
    if fmt not in ("webm", "mp4"):
        raise ValueError(f"output_format must be webm or mp4, got {fmt!r}")
    try:
        fps_param = int(params.get("fps") or 0)
    except (TypeError, ValueError):
        raise ValueError(f"fps must be an integer, got {params.get('fps')!r}") from None
    bg_color = _parse_hex_color(str(params.get("background_color") or "#00FF00"))
    codec_param = str(params.get("video_codec") or "auto").strip().lower()
    if codec_param not in ("auto", "h264", "mpeg4"):
        raise ValueError(
            "video_codec must be auto, h264 or mpeg4, got "
            + repr(params.get("video_codec"))
        )
    try:
        quality_param = int(params.get("video_quality") or 0)
    except (TypeError, ValueError):
        raise ValueError(
            "video_quality must be an integer, got " + repr(params.get("video_quality"))
        ) from None
    if not 0 <= quality_param <= 100:
        raise ValueError("video_quality must be in [0, 100], got " + str(quality_param))

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise InvalidInputError(f"Cannot open video: {input_path}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    src_fps = 30.0 if src_fps <= 0 else float(src_fps)
    out_fps = src_fps if fps_param <= 0 else float(fps_param)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    tmpdir = None
    frames = 0
    used_fourcc: Optional[str] = None
    try:
        if fmt == "webm":
            ffmpeg = shutil.which("ffmpeg")
            if not ffmpeg:
                raise DependencyMissingError(
                    "ffmpeg not found on PATH: required for alpha webm output "
                    "(libvpx-vp9 yuva420p). Install ffmpeg or use output_format=mp4."
                )
            tmpdir = tempfile.mkdtemp(prefix="ben2_frames_")
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            pil_frame = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            rgba = _matte_pil(pil_frame, session)
            if fmt == "webm":
                rgba.save(os.path.join(tmpdir, f"{frames:06d}.png"), "PNG")
            else:
                if writer is None:
                    writer, used_fourcc = _open_mp4_writer(
                        out_path, out_fps, rgba.size, codec_param, quality_param
                    )
                bg = Image.new("RGB", rgba.size, bg_color)
                bg.paste(rgba, mask=rgba.split()[3])
                writer.write(cv2.cvtColor(np.asarray(bg), cv2.COLOR_RGB2BGR))
            frames += 1
            if total > 0:
                progress(min(0.99, frames / total), f"frame {frames}/{total}")
            elif frames % 30 == 0:
                progress(0.0, f"frame {frames}")
        if frames == 0:
            raise InvalidInputError("No frames found in the video.")
        if fmt == "webm":
            cmd = [
                ffmpeg,
                "-y",
                "-framerate",
                str(out_fps),
                "-i",
                os.path.join(tmpdir, "%06d.png"),
                "-c:v",
                "libvpx-vp9",
                "-pix_fmt",
                "yuva420p",
                "-auto-alt-ref",
                "0",
                str(out_path),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                raise RuntimeError(f"ffmpeg failed ({proc.returncode}): {proc.stderr[-2000:]}")
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if tmpdir:
            shutil.rmtree(tmpdir, ignore_errors=True)

    progress(1.0, "done")
    return {
        "model": model_name,
        "output_format": fmt,
        "frames": frames,
        "fps": out_fps,
        "video_codec": used_fourcc,
        "has_alpha": fmt == "webm",
        "output_size_bytes": out_path.stat().st_size if out_path.is_file() else 0,
    }


_EXECUTORS = {"matte": _execute_matte, "matte_video": _execute_matte_video}
_MAX_BYTES = {"matte": MAX_IMAGE_BYTES, "matte_video": MAX_VIDEO_BYTES}


# ---------------------------------------------------------------------------
# 异步任务登记（ADAPTER_API §4.2；仅在请求显式 async=true 时启用）
# ---------------------------------------------------------------------------
_TASKS: Dict[str, dict] = {}


def _error_code_for(exc: Exception) -> str:
    if isinstance(exc, ModelSelectionError):
        return "INVALID_PARAMS"
    if isinstance(exc, ModelLocalMissingError):
        return "MODEL_NOT_LOADED"
    if isinstance(exc, InvalidInputError):
        return "INVALID_INPUT"
    if isinstance(exc, FileNotFoundError):
        return "FILE_NOT_FOUND"
    return "INFERENCE_ERROR"


def _run_task(task_id: str, capability: str, input_path: Path, out_path: Path, params: dict, model_name: str):
    def progress(value: float, message: str) -> None:
        task = _TASKS.get(task_id)
        if task is not None:
            task["progress"] = round(float(value), 4)
            task["message"] = message

    t0 = time.time()
    try:
        metadata = _EXECUTORS[capability](input_path, out_path, params, model_name, progress)
        _TASKS[task_id].update(
            status="completed",
            progress=1.0,
            message="done",
            result=str(out_path),
            output_path=str(out_path),
            metadata=metadata,
            elapsed_seconds=round(time.time() - t0, 3),
        )
    except Exception as exc:  # noqa: BLE001 - 任务态需完整记录失败原因
        logger.exception("Async task %s failed", task_id)
        _TASKS[task_id].update(
            status="failed",
            message=str(exc),
            error_code=_error_code_for(exc),
            elapsed_seconds=round(time.time() - t0, 3),
        )


# ---------------------------------------------------------------------------
# HTTP 层（ADAPTER_API.md + MODULE_SPEC §5 产物协议）
# ---------------------------------------------------------------------------
app = FastAPI(
    title="EntryPoint ben2 adapter",
    version="0.1.0",
    description="EntryPoint BEN2 图像抠图 / 视频抠像模块",
)


def _error(status_code: int, error_code: str, message: str, detail: Optional[str] = None):
    return JSONResponse(
        status_code=status_code,
        content={
            "status": "error",
            "error_code": error_code,
            "message": message,
            "detail": detail,
        },
    )


@app.get("/health")
async def health():
    # 服务级存活语义（对齐 birefnet/rembg 惯例）：进程可服务即 200；会话懒加载，
    # 模型就绪细节经 body.ready / /info 暴露。若在此对"未加载"返回 503，
    # daemon 健康门禁（等 2xx）会与懒加载互等死锁。
    return JSONResponse(
        content={
            "status": "ok",
            "ready": bool(_sessions),
            "model": next(iter(_sessions), None),
        },
        status_code=200,
    )


@app.get("/info")
async def info():
    degraded, degraded_reason = _degradation()
    return {
        "module_id": EP_MODULE_ID,
        "name": "BEN2 图像/视频抠图",
        "version": "0.1.0",
        "model_id": next(iter(_sessions), None) or EP_MODEL_NAME,
        "device": EP_DEVICE,
        "backend": EP_BACKEND,
        "capabilities": CAPABILITIES,
        # 诊断字段（与 module.toml [compute].backends 保持一致）
        "backends": ["cuda", "rocm", "openvino", "cpu"],
        "ep_backend": EP_BACKEND,
        "requested_providers": provider_names(PROVIDERS),
        "providers": _effective_providers,
        # ADAPTER_API §2.2：实际挂载可见性（会话创建后的真实 EP 列表）；
        # 会话未创建时 effective 为空、degraded=false（未知，不谎报）
        "effective_providers": list(_effective_providers),
        "degraded": degraded,
        "degraded_reason": degraded_reason,
        "ready": bool(_sessions),
        # 异步为按请求 opt-in（params.async=true）；未声明 supports_async，
        # 管线引擎默认走同步模式（ADAPTER_API §4.1/§4.2）。
        "experimental_capabilities": ["matte_video"],
    }


@app.get("/task/{task_id}")
async def task_status(task_id: str):
    task = _TASKS.get(task_id)
    if task is None:
        return _error(404, "INVALID_PARAMS", f"Unknown task_id: {task_id}")
    return task


@app.post("/predict/{capability}")
async def predict(
    capability: str,
    request: Request,
    file: Optional[UploadFile] = File(None),
    input_path_form: Optional[str] = Form(None, alias="input_path"),
    params_form: Optional[str] = Form(None, alias="params"),
    model_form: Optional[str] = Form(None, alias="model"),
):
    """统一能力入口（ADAPTER_API §2.3 格式 A/B + MODULE_SPEC §5 产物协议）。"""
    t0 = time.time()

    if capability not in _EXECUTORS:
        return _error(
            404,
            "INVALID_CAPABILITY",
            f"Unknown capability: {capability}",
            f"Available: {', '.join(sorted(_EXECUTORS))}",
        )

    params: dict = {}
    model_override: Optional[str] = None
    want_async = False
    source_name = ""
    work_path: Optional[Path] = None
    temp_input: Optional[Path] = None

    content_type = request.headers.get("content-type", "")
    try:
        if "application/json" in content_type:
            body = await request.json()
            raw_params = body.get("params") or {}
            params = raw_params if isinstance(raw_params, dict) else {}
            want_async = bool(body.get("async") or params.get("async"))
            input_path = body.get("input_path")
            if not input_path:
                return _error(
                    400,
                    "INVALID_INPUT",
                    "No input provided (need 'input_path' in JSON body or 'file' in multipart)",
                )
            work_path = Path(str(input_path))
            if not work_path.is_file():
                return _error(400, "FILE_NOT_FOUND", f"input_path not found: {input_path}")
            source_name = work_path.name
        else:
            if params_form:
                try:
                    parsed = json.loads(params_form)
                    if isinstance(parsed, dict):
                        params = parsed
                except json.JSONDecodeError:
                    return _error(400, "INVALID_PARAMS", "params is not valid JSON")
            want_async = bool(params.get("async"))
            model_override = model_form
            if file is not None and file.filename:
                data = await file.read()
                if not data:
                    return _error(400, "INVALID_INPUT", "Empty uploaded file.")
                source_name = file.filename
                ws = Path(EP_WORKSPACE)
                (ws / EP_MODULE_ID).mkdir(parents=True, exist_ok=True)
                temp_input = ws / EP_MODULE_ID / f"input_{uuid.uuid4().hex[:8]}_{Path(file.filename).name}"
                temp_input.write_bytes(data)
                work_path = temp_input
            elif input_path_form:
                work_path = Path(input_path_form)
                if not work_path.is_file():
                    return _error(400, "FILE_NOT_FOUND", f"input_path not found: {input_path_form}")
                source_name = work_path.name
            else:
                return _error(
                    400,
                    "INVALID_INPUT",
                    "Provide either a multipart 'file' or an 'input_path' field.",
                )
    except Exception as exc:  # noqa: BLE001
        logger.exception("Failed to parse request")
        return _error(400, "INVALID_INPUT", f"Failed to parse request: {exc}")

    try:
        requested = str(params.get("model") or "").strip()
        if requested:
            model_override = requested
        model_name = model_override or EP_MODEL_NAME
        if model_name not in MODEL_TARGET_DIRS and model_name != EP_MODEL_NAME:
            raise ModelSelectionError(
                f"未知的模型变体: {model_name!r}；可选: {', '.join(MODEL_TARGET_DIRS)}"
            )

        limit = _MAX_BYTES[capability]
        size = work_path.stat().st_size
        if size > limit:
            return _error(
                413,
                "INVALID_INPUT",
                f"Input exceeds {limit // (1024 * 1024)} MB limit for capability '{capability}'.",
            )

        # 输出路径：管线注入的 params.output_path（MODULE_SPEC §5）优先，否则 workspace
        ext = ".png" if capability == "matte" else f".{str(params.get('output_format') or 'mp4').strip().lower()}"
        injected = params.get("output_path")
        if injected:
            out_path = Path(str(injected))
            out_path.parent.mkdir(parents=True, exist_ok=True)
        else:
            ws = Path(EP_WORKSPACE)
            ws.mkdir(parents=True, exist_ok=True)
            stem = Path(source_name).stem or "output"
            out_path = ws / f"{stem}_{uuid.uuid4().hex[:8]}{ext}"

        if want_async:
            task_id = uuid.uuid4().hex
            _TASKS[task_id] = {
                "status": "running",
                "progress": 0.0,
                "message": "queued",
                "capability": capability,
            }
            loop = asyncio.get_running_loop()
            loop.run_in_executor(
                None, _run_task, task_id, capability, work_path, out_path, params, model_name
            )
            logger.info("Accepted async task %s (%s -> %s)", task_id, source_name, out_path)
            return {"status": "accepted", "task_id": task_id}

        def _progress(value: float, message: str) -> None:
            logger.debug("progress %.3f %s", value, message)

        metadata = await asyncio.to_thread(
            _EXECUTORS[capability], work_path, out_path, params, model_name, _progress
        )
    except ModelSelectionError as exc:
        logger.warning("Unknown model variant requested: %s", exc)
        return _error(400, "INVALID_PARAMS", str(exc))
    except ModelLocalMissingError as exc:
        logger.error("Model weights missing: %s", exc)
        return _error(503, "MODEL_NOT_LOADED", str(exc))
    except InvalidInputError as exc:
        logger.error("Invalid input: %s", exc)
        return _error(400, "INVALID_INPUT", str(exc))
    except FileNotFoundError as exc:
        return _error(400, "FILE_NOT_FOUND", str(exc))
    except DependencyMissingError as exc:
        logger.error("Runtime dependency missing: %s", exc)
        return _error(500, "INTERNAL_ERROR", str(exc))
    except ValueError as exc:
        logger.error("Parameter/inference error: %s", exc)
        return _error(500, "INFERENCE_ERROR", f"Inference error: {exc}")
    except Exception as exc:  # noqa: BLE001
        logger.exception("Inference failed")
        return _error(500, "INFERENCE_ERROR", f"Inference error: {exc}")
    finally:
        # 同步路径：上传件落盘副本用完即删（异步路径由任务线程持有，不在此清理）
        if temp_input is not None and not want_async:
            try:
                temp_input.unlink()
            except OSError:
                pass

    elapsed = round(time.time() - t0, 3)
    logger.info("Done: %s -> %s (%.2fs)", source_name, out_path, elapsed)
    return {
        "status": "completed",
        "output_type": "file",
        "result": str(out_path),
        "output_path": str(out_path),
        "metadata": metadata,
        "elapsed_seconds": elapsed,
    }


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    logger.info(
        "Starting ben2 adapter on %s:%d (model=%s, backend=%s, providers=%s, workspace=%s)",
        EP_HOST,
        EP_PORT,
        EP_MODEL_NAME,
        EP_BACKEND,
        provider_names(PROVIDERS),
        EP_WORKSPACE,
    )
    uvicorn.run(app, host=EP_HOST, port=EP_PORT, log_level=EP_LOG_LEVEL.lower())
