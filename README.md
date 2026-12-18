# BEN2 图像抠图 / 视频抠像模块

基于 [BEN2 (Background Erase Network 2)](https://github.com/PramaLLC/BEN2)（MIT，
arXiv 2501.06230）官方 ONNX 权重的抠图模块。ONNX Runtime 多 EP 直跑：
cuda / rocm / openvino / cpu 同一份 `BEN2_Base.onnx`、同一 adapter，按
`EP_BACKEND` 分派 provider（恒以 CPU 兜底收尾）。

## 功能

| 能力 | 输入 → 输出 | 说明 |
|---|---|---|
| `matte` | image → image | 图像 alpha 抠图，输出透明 PNG（保留原分辨率） |
| `matte_video` | video → video | **实验性**视频抠像：默认 mp4（纯色底合成，无 alpha）；webm（VP9 + alpha）需带 alpha 能力的 ffmpeg 构建 |

### matte 推理口径（对齐上游 `onnx_run.py`）

- 预处理：RGB → resize 1024×1024（bilinear）→ `/255` → CHW float32。
  **无 ImageNet mean/std 归一化**——这是与 `birefnet` 模块的关键差异，勿照抄。
- 后处理：输出已是 alpha 概率（**不再 sigmoid**）→ min-max 归一 → uint8 →
  resize 回原尺寸 → `putalpha` 合成 RGBA PNG。

### matte_video 实现与依赖选型（关键判断）

**核实结论（2026-12-13）**：上游 `segment_video` 是 torch 版 `BEN_Base` 的**类方法**
（`BEN2.py` 内 `def segment_video(...)`），import 链为
`torch / torchvision / timm / einops / cv2`，编码阶段 `subprocess` 调**系统 ffmpeg**；
ONNX 权重**不覆盖**该能力。上游安装方式为 `pip install git+https://github.com/PramaLLC/BEN2.git`
（PyPI 无 `ben2` 包，实测 `pypi.org/pypi/ben2/json` 返回 Not Found）。

**本模块选择**：不引入 torch，用 ONNX 会话重写上游帧循环（上游 `segment_video`
本身是**逐帧 `self.inference(...)`、无时序建模**，故结构上可平移），依赖只多
`opencv-python-headless` + 系统 ffmpeg。代价与差异：

| 维度 | 上游 torch 路径 | 本模块 ONNX 路径 |
|---|---|---|
| 依赖体积 | torch 全家桶（+timm/einops，GB 级，安装 15–20 分钟） | 仅 +opencv-python-headless（约数十 MB） |
| 跨平台 | 需匹配 torch/CUDA 轮子 | 与 matte 同一 ONNX 栈，无额外平台分支 |
| 逐帧结果一致性 | 基准 | **未实测**（见「未实测项」） |
| 帧缓存 | `foregrounds` 列表全量驻留内存 | 流式处理，不缓存全量帧（长视频内存更稳） |
| 音轨 | mp4 分支 best-effort 合入原音轨 | **未实现**（TODO） |
| 编码参数 | webm: libvpx-vp9 / yuva420p / `-auto-alt-ref 0`；mp4: cv2 `mp4v` | 同上游 |

> 因此 `matte_video` 在 `/info` 中标注 `experimental_capabilities`；
> `matte` 不受影响（不 import cv2）。

## 快速开始

```bash
# 安装依赖（cpu 基础栈）
pip install -r requirements.txt

# 启动服务（默认端口 8902）
python adapter.py

# 冒烟
curl http://127.0.0.1:8902/health
curl -X POST http://127.0.0.1:8902/predict/matte -F "file=@photo.jpg"
curl -X POST http://127.0.0.1:8902/predict/matte_video -F "file=@clip.mp4" \
     -F 'params={"output_format":"webm"}'
```

## 计算后端

| backend | ORT 发行版 | provider options | 备注 |
|---|---|---|---|
| `cuda` | `onnxruntime-gpu` | `device_id = {EP_DEVICE_INDEX}` | 需主机 CUDA 12.x + cuDNN 9 |
| `rocm` | `onnxruntime-rocm` | `device_id = {EP_DEVICE_INDEX}` | **实验性**：仅 linux wheel，未真机验证 |
| `openvino` | `onnxruntime-openvino` | `device_type = {OPENVINO_DEVICE}` | Intel CPU/GPU/NPU |
| `cpu` | `onnxruntime` | — | 回退兜底，始终可用 |

ORT 各发行 wheel 共享 `onnxruntime` 包命名空间、**单 venv 互斥**，平台经
`[runtime].requirements_by_backend` 按后端安装对应文件；手动部署请为每个后端建独立 venv。
`ort_ep.py` 逐字拷贝自 `modules/birefnet/ort_ep.py`（模块目录自包含，不跨模块 import）。

## 模型与权重

| 变体 id | target_dir | 权重文件名 | 大小 | sha256 |
|---|---|---|---|---|
| `ben2-base` | `ben2-base` | `BEN2_Base.onnx` | 222,932,053 B（≈213 MiB） | `22cea62108ff53b7ccc20f7a008bf30494228d84b1687f29ecbe76936a998101` |

以上四项均于 2026-12-13 经 HuggingFace API（`/api/models/PramaLLC/BEN2?blobs=true`）核实：
仓库 `PramaLLC/BEN2`、`gated=false`、card `license: mit`。

**为何声明 `source = "url"` 而非 `source = "huggingface"`**：平台 HF 路径走
`snapshot_download` 整仓拉取，而该仓另有 `BEN2_Base.pth`（1,134,584,206 B）、
`model.safetensors`（380,577,976 B）与演示图，整仓约 1.7 GB，运行时只用得上 213 MB 的
ONNX；url 直链只落一个文件，且与单文件 `sha256` 校验门禁（MODULE_SPEC §2.4
「目标目录内载荷文件须恰有一个」）语义吻合。

- 代价：url 源**不享受** `[models] hf_endpoint` 镜像注入；HF 不可达时需手动把
  `BEN2_Base.onnx` 放入 `<models>/ben2-base/`（手动放置不做校验）。
- **ModelScope 镜像（2026-12-13 核实）**：`PramaLLC/BEN2` 存在，`BEN2_Base.onnx` =
  222,932,053 B、sha256 `22cea621…998101` 与本模块声明**完全一致**；本次实测权重即从该镜像
  下载（`/api/v1/models/PramaLLC/BEN2/repo?Revision=master&FilePath=BEN2_Base.onnx`）。
  清单 `[[models]].url` 已由平台侧改写为 ModelScope 直链
  （`https://modelscope.cn/models/PramaLLC/BEN2/resolve/master/BEN2_Base.onnx`）。
- 查找顺序：`EP_MODELS_ROOT/ben2-base/` → `EP_MODEL_DIR/`；目录内无约定名但恰有一个
  `*.onnx` 时按手动放置宽容接受。权重缺失时返回 `503 MODEL_NOT_LOADED` 并附期望路径，
  **绝不静默联网下载**。

## API

### GET /health

进程可服务即 200（`{"status":"ok","ready":<bool>,"model":...}`）。会话懒加载，
就绪细节经 body / `/info` 暴露——与 birefnet/rembg 同惯例，避免 daemon 健康门禁与懒加载互等死锁。

### GET /info

契约字段（ADAPTER_API §2.2）：`module_id` / `name` / `version` / `model_id` /
`device` / `backend` / `capabilities`；诊断字段：`ep_backend` /
`requested_providers` / `providers`（session 实际激活 EP）/ `experimental_capabilities`。

### POST /predict/{capability}

未知 capability → `404 INVALID_CAPABILITY`。输入支持 multipart `file`、
multipart/JSON `input_path`（格式 A/B）。响应恒为文件产物：

```json
{"status":"completed","output_type":"file","result":"<abs path>","output_path":"<abs path>",
 "metadata":{...},"elapsed_seconds":1.23}
```

| 参数 | 能力 | 类型 | 说明 |
|---|---|---|---|
| `model` | 两者 | string | 变体覆盖（`ben2-base`）；缺省用激活变体 |
| `output_format` | matte_video | select webm/mp4 | **默认 mp4**（合成到 `background_color`，无 alpha）；webm 需带 alpha 能力的 ffmpeg 构建（本机内置 ffmpeg 9.0 essentials 与 PyAV 均会丢 alpha，见「实测记录」） |
| `fps` | matte_video | integer | 0 = 沿用源帧率 |
| `background_color` | matte_video | string | mp4 背景色 `#RRGGBB`，默认 `#00FF00` |

`output_format` 同时对齐 MODULE_SPEC §5 产物协议：管线执行器注入 `params.output_path`
时写该路径并返回 `output_type = "file"`（本能力输出天然是文件，不走 JSON 分支）。

### 长任务（ADAPTER_API §4）

- **默认同步**（§4.1）：推理在 `asyncio.to_thread` 工作线程执行，事件循环不被阻塞，
  期间 `/health`、`/info` 仍可响应。管线节点 per-node 超时需按视频长度放宽。
- **可选异步**（§4.2）：请求带 `params.async = true`（或 JSON body `"async": true`）时
  返回 `{"status":"accepted","task_id":...}`，经 `GET /task/{task_id}` 轮询
  `status / progress / message / result / output_path`。
  **`/info` 未声明 `supports_async`**，故管线引擎默认仍走同步模式；异步为按请求 opt-in。
- **取消边界**（§4.3）：客户端断开后平台不再等待，adapter **无法中断**已在执行的推理，
  当前请求会自然收尾；期间不实现协作式取消（TODO）。被中断的请求可能留下不完整中间文件，
  该路径归任务工作目录所有，由平台回收清理。

## 实测记录（2026-12-13，本机）

环境：RTX 5090 D / CUDA 13.3 / onnxruntime-gpu 1.32 + `nvidia-cudnn-cu13` 9.29
（venv `runtime/venvs/ben2--cuda`；adapter 经 `onnxruntime.preload_dlls()` 加载 cuDNN）。

| 能力 | 输入 | 产物 | 耗时 |
|---|---|---|---|
| `matte` | 4608×1280 PNG | RGBA PNG（alpha 0–255，透明像素 78.8%） | 冷启 2.9 s（含会话加载）/ 热 0.36 s |
| `matte_video` webm | 6 s / 150 帧 / 640×360 | 150 帧 VP9 webm | 20.0 s |
| `matte_video` mp4 | 同上 | 150 帧 mp4（合成到 #00FF00） | 13.9 s |

- 显存：adapter 进程 GPU 专用内存峰值 **5688 MB**（含 CUDA context），进程工作集 ≈1600 MB；
  `min_vram_mb = 5688`（实测峰值）、`vram_estimate_mb = 6144`（峰值 + 约 8% 余量）、
  `ram_estimate_mb = 1600`。
- ⚠ **webm alpha 在本机不成立**：内置 `runtime/bin/ffmpeg`（9.0 essentials）与 PyAV 19.1 的
  libvpx-vp9 均丢弃 alpha（输出 `pix_fmt=yuv420p`，原生 vp9 解码器复验 alpha 恒 255）。
  需要透明结果时请改用 `output_format = "mp4"`（纯色底合成），或换用支持 alpha 的 ffmpeg 构建。

## 未实测项（诚实声明）

1. ONNX 档与 torch 档的逐帧结果一致性：**未实测**（本模块视频路径与上游 torch 路径的差异见上表）。
2. rocm / openvino 后端在本模块上的真机可用性：**未验证**（cuda 已实测可用）。

## 许可

- 本适配层代码：MIT（与 `module.toml [module].license` 对齐；`LICENSE` 取上游 MIT 原文）。
- 模型权重：MIT（`PramaLLC/BEN2`，HF card `license: mit`；上游 `LICENSE` 版权行
  `Copyright (c) 2025 Prama LLC`）。未做合规审计。
- `ort_ep.py`：MIT，拷贝自本仓库 `modules/birefnet/`。

## 待平台侧处理（不在本模块可写范围）

- `category` 枚举（MODULE_SPEC §2.1）无 `matting` / 视频抠像类目，本模块取最接近的
  `image` + `genre = "matting"`；若需独立类目需扩枚举。
- `scripts/sync-model-repos.sh` 的 `MOD_TO_REPO` 与 `docs/MODEL_REPOS.md` 适配矩阵
  尚无 `ben2` 条目（建议 `EntryPoint_BEN2|https://github.com/PramaLLC/BEN2|BEN2 图像/视频抠图`）。
