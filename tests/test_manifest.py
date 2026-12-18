"""module.toml 关键字段断言（tomllib，系统 python 可跑，无需安装依赖）。

验收点：id/目录名一致、category/genre、backends 词表与默认后端、
requirements_by_backend 四文件齐备、双能力声明（matte/matte_video）、
权重声明（url 源 + sha256 + target_dir）、镜像规则。

权重断言刻意写成**与来源无关**的形式：url 只校验 scheme/host 合法与落盘载荷后缀，
sha256 只校验小写 hex 形状，体积/显存只校验取值域——不硬编码具体 URL 或某次
实测数字，以后再换源（HuggingFace ↔ ModelScope ↔ 其它直链）不会再次过时。
"""

import re
import tomllib
import unittest
from pathlib import Path
from urllib.parse import urlparse

MODULE_DIR = Path(__file__).resolve().parents[1]
MANIFEST_PATH = MODULE_DIR / "module.toml"

CATEGORY_ENUM = {"asr", "tts", "denoise", "ocr", "image", "translate", "video", "face", "custom"}
BACKEND_ENUM = {"cuda", "rocm", "openvino", "directml", "vulkan", "cpu"}
IO_ENUM = {"audio", "video", "image", "text", "json", "file"}
REPO_SOURCE_ENUM = {"huggingface", "modelscope"}
# 允许的权重直链 host（换源只需在此增补，断言里不硬编码具体 URL）
URL_HOST_ALLOWLIST = {"huggingface.co", "hf-mirror.com", "modelscope.cn"}
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
REPO_ID_RE = re.compile(r"^[^/\s]+/[^/\s]+$")


class Ben2ManifestTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = tomllib.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    def test_identity_and_classification(self):
        mod = self.m["module"]
        self.assertEqual(mod["id"], "ben2")
        self.assertEqual(mod["id"], MODULE_DIR.name)
        self.assertIn(mod["category"], CATEGORY_ENUM)
        self.assertEqual(mod["category"], "image")
        self.assertEqual(mod["genre"], "matting")
        self.assertEqual(mod["license"], "MIT")

    def test_runtime(self):
        rt = self.m["runtime"]
        self.assertEqual(rt["type"], "python")
        self.assertTrue(rt["python_version"])
        self.assertEqual(rt["entrypoint"], "adapter.py")
        self.assertEqual(rt["start_command"], "{venv_python} {MODULE_DIR}/{entrypoint}")
        self.assertTrue((MODULE_DIR / rt["requirements"]).is_file())

    def test_backends_order_and_default(self):
        compute = self.m["compute"]
        self.assertEqual(compute["backends"], ["cuda", "rocm", "openvino", "cpu"])
        self.assertLessEqual(set(compute["backends"]), BACKEND_ENUM)
        self.assertEqual(compute["default_backend"], "cuda")
        self.assertIn(compute["default_backend"], compute["backends"])
        self.assertGreater(compute["min_vram_mb"], 0)
        self.assertLessEqual(compute["min_vram_mb"], compute["vram_estimate_mb"])

    def test_requirements_by_backend_files_exist(self):
        rbb = self.m["runtime"]["requirements_by_backend"]
        self.assertEqual(
            rbb,
            {
                "cuda": "requirements-cuda.txt",
                "rocm": "requirements-rocm.txt",
                "openvino": "requirements-openvino.txt",
            },
        )
        for rel in rbb.values():
            self.assertTrue((MODULE_DIR / rel).is_file(), f"missing file: {rel}")

    def test_compute_env_device_injection(self):
        env = self.m["compute"]["env"]
        self.assertEqual(env["cuda"]["CUDA_VISIBLE_DEVICES"], "{device_index}")
        self.assertEqual(env["rocm"]["HIP_VISIBLE_DEVICES"], "{device_index}")
        self.assertEqual(env["openvino"]["OPENVINO_DEVICE"], "{device_name}")

    def test_capabilities(self):
        caps = {c["name"]: c for c in self.m["interface"]["capabilities"]}
        self.assertEqual(set(caps), {"matte", "matte_video"})
        for cap in caps.values():
            self.assertIn(cap["input_type"], IO_ENUM)
            self.assertIn(cap["output_type"], IO_ENUM)
        self.assertEqual(caps["matte"]["input_type"], "image")
        self.assertEqual(caps["matte"]["output_type"], "image")
        self.assertEqual(caps["matte_video"]["input_type"], "video")
        self.assertEqual(caps["matte_video"]["output_type"], "video")
        self.assertIn("model", caps["matte"]["params"])
        video_params = caps["matte_video"]["params"]
        self.assertEqual(video_params["output_format"]["options"], ["webm", "mp4"])

    def test_model_declaration(self):
        models = self.m["models"]
        self.assertEqual(len(models), 1, "BEN2 当前只声明单档权重")
        model = models[0]
        self.assertEqual(model["id"], "ben2-base")
        self.assertEqual(model["source"], "url")
        self.assertEqual(model["target_dir"], "ben2-base")
        self.assertTrue(model.get("default"))
        # url 断言与来源无关：只校验 scheme/host 合法 + 落盘为 ONNX 载荷
        # （主源已由 HuggingFace 直链改为 ModelScope 直链，硬编码 URL 会再次过时）
        parsed = urlparse(model["url"])
        self.assertEqual(parsed.scheme, "https")
        self.assertIn(parsed.hostname, URL_HOST_ALLOWLIST)
        self.assertTrue(
            parsed.path.endswith(".onnx"),
            f"url 尾段不是 .onnx: {model['url']}",
        )
        # sha256 只校验形状（小写 hex 64），具体摘要随源/版本走
        self.assertRegex(model["sha256"], SHA256_RE)
        # 体积/显存只校验取值域与模块级一致性，不钉死某次实测数字
        self.assertGreater(model["size_estimate_mb"], 0)
        self.assertGreaterEqual(model["vram_estimate_mb"], self.m["compute"]["min_vram_mb"])
        self.assertEqual(
            model["vram_estimate_mb"], self.m["compute"]["vram_estimate_mb"]
        )

    def test_mirrors_follow_spec_rules(self):
        # MODULE_SPEC §2.4：mirror 源须与主源不同、只允许仓库类来源、repo_id 非空。
        # 主源已是 url 直链 → 不得声明同名/同源 mirror；声明了则必须合规。
        for model in self.m["models"]:
            for mirror in model.get("mirrors", []):
                with self.subTest(model=model["id"], mirror=mirror.get("repo_id")):
                    self.assertIn(mirror["source"], REPO_SOURCE_ENUM)
                    self.assertNotEqual(mirror["source"], model["source"])
                    self.assertRegex(mirror["repo_id"], REPO_ID_RE)

    def test_gitignore_covers_target_dirs(self):
        text = (MODULE_DIR / ".gitignore").read_text(encoding="utf-8")
        for entry in (".venv/", "__pycache__/", "*.pyc", ".pytest-tmp/"):
            self.assertIn(entry, text)
        for model in self.m["models"]:
            self.assertIn(f"{model['target_dir']}/", text)

    def test_license_file_present(self):
        self.assertTrue((MODULE_DIR / "LICENSE").is_file())


if __name__ == "__main__":
    unittest.main()
