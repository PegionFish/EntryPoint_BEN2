"""adapter 端点自测（stub 模式：系统无 fastapi/uvicorn 时注入最小替身）。

覆盖 ADAPTER_API §2.1 / §2.2 的响应形状：
- GET /health → 200 {"status":"ok","ready":...,"model":...}
- GET /info   → module_id / name / version / model_id / device / backend / capabilities

不加载模型、不起 HTTP 服务、不需要 onnxruntime / cv2。
"""

import asyncio
import importlib
import json
import sys
import types
import unittest
from pathlib import Path

MODULE_DIR = Path(__file__).resolve().parents[1]
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))


def _install_stubs() -> bool:
    """fastapi/uvicorn 缺失时注入最小替身；已安装则返回 False（走真实依赖）。"""
    try:
        import fastapi  # noqa: F401
        import uvicorn  # noqa: F401

        return False
    except Exception:
        pass

    class _App:
        def __init__(self, *args, **kwargs):
            self.routes = {}

        def _register(self, method, path):
            def deco(func):
                self.routes[(method, path)] = func
                return func

            return deco

        def get(self, path):
            return self._register("GET", path)

        def post(self, path):
            return self._register("POST", path)

    class _Marker:
        def __init__(self, *args, **kwargs):
            pass

    class _JSONResponse:
        def __init__(self, content=None, status_code=200):
            self.content = content
            self.status_code = status_code

    fastapi = types.ModuleType("fastapi")
    fastapi.FastAPI = _App
    fastapi.File = lambda *a, **k: None
    fastapi.Form = lambda *a, **k: None
    fastapi.Request = _Marker
    fastapi.UploadFile = _Marker
    responses = types.ModuleType("fastapi.responses")
    responses.JSONResponse = _JSONResponse
    fastapi.responses = responses
    uvicorn = types.ModuleType("uvicorn")
    uvicorn.run = lambda *a, **k: None

    sys.modules["fastapi"] = fastapi
    sys.modules["fastapi.responses"] = responses
    sys.modules["uvicorn"] = uvicorn
    return True


STUBBED = _install_stubs()
adapter = importlib.import_module("adapter")


class EndpointShapeTest(unittest.TestCase):
    def test_health_ok_without_session(self):
        resp = asyncio.run(adapter.health())
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.content["status"], "ok")
        self.assertFalse(resp.content["ready"])  # 懒加载：未推理前无会话
        self.assertIsNone(resp.content["model"])

    def test_info_contract_fields(self):
        body = asyncio.run(adapter.info())
        for key in ("module_id", "name", "version", "model_id", "device", "backend", "capabilities"):
            self.assertIn(key, body)
        self.assertEqual(body["module_id"], "ben2")
        names = {c["name"] for c in body["capabilities"]}
        self.assertEqual(names, {"matte", "matte_video"})
        # JSON 可序列化（FastAPI 直接返回 dict）
        json.dumps(body)
        self.assertIn("matte_video", body["experimental_capabilities"])

    def test_capabilities_match_manifest(self):
        import tomllib

        manifest = tomllib.loads((MODULE_DIR / "module.toml").read_text(encoding="utf-8"))
        declared = {c["name"]: c for c in manifest["interface"]["capabilities"]}
        served = {c["name"]: c for c in adapter.CAPABILITIES}
        self.assertEqual(set(declared), set(served))
        for name, cap in declared.items():
            self.assertEqual(served[name]["input_type"], cap["input_type"])
            self.assertEqual(served[name]["output_type"], cap["output_type"])
            self.assertEqual(set(served[name]["params"]), set(cap["params"]))


class MattePipelineTest(unittest.TestCase):
    """不依赖 onnxruntime 的纯函数路径：预处理 / alpha 后处理 / 颜色解析。"""

    def test_preprocess_shape_and_range(self):
        import numpy as np
        from PIL import Image

        img = Image.new("RGB", (640, 480), (255, 0, 0))
        x = adapter._preprocess(img)
        self.assertEqual(x.shape, (1, 3, 1024, 1024))
        self.assertEqual(x.dtype.name, "float32")
        self.assertGreaterEqual(float(x.min()), 0.0)
        self.assertLessEqual(float(x.max()), 1.0)  # 无 mean/std 归一化：值域保持 [0,1]

    def test_alpha_minmax_no_sigmoid(self):
        import numpy as np

        raw = np.array([[[0.0, 0.5], [1.0, 0.25]]], dtype=np.float32)
        alpha = adapter._alpha_from_output(raw)
        self.assertEqual(alpha.shape, (2, 2))
        self.assertEqual(int(alpha.min()), 0)
        self.assertEqual(int(alpha.max()), 255)

    def test_parse_hex_color(self):
        self.assertEqual(adapter._parse_hex_color("#00FF00"), (0, 255, 0))
        self.assertEqual(adapter._parse_hex_color("0f0"), (0, 255, 0))
        with self.assertRaises(ValueError):
            adapter._parse_hex_color("green")

    def test_unknown_capability_maps_to_error(self):
        # 能力分派表即 404 INVALID_CAPABILITY 的依据
        self.assertEqual(set(adapter._EXECUTORS), {"matte", "matte_video"})
        self.assertEqual(set(adapter._MAX_BYTES), {"matte", "matte_video"})


if __name__ == "__main__":
    unittest.main()
