"""CPU-only release tests. Fixtures are fake files, never model weights."""

import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from video_runtime import (
    AssetError, FORMAL_CONFIGS, check_training_assets, data_preflight,
    inference_config, load_config, logging_config, model_directory, resolve_csv_path,
)
from test_video_cache import metadata


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.env = {k: v for k, v in os.environ.items() if not k.startswith(("DIDO_", "WANDB_"))}
        self.env.update(PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="")
        model = self.base / "models/Wan2.2-TI2V-5B"
        (model / "google/umt5-xxl").mkdir(parents=True)
        for name in ("config.json", "models_t5_umt5-xxl-enc-bf16.pth", "Wan2.2_VAE.pth", "model.safetensors"):
            (model / name).write_text("{}")
        self.env["DIDO_WAN_MODELS_ROOT"] = str(model.parent)
        self.env["DIDO_OUTPUT_ROOT"] = str(self.base / "outputs")
        checkpoint = self.base / "model.pt"
        checkpoint.touch()
        self.env["DIDO_TURBO_INIT_CKPT"] = str(checkpoint)
        for dataset in ("LIBERO", "ROBOTWIN"):
            annotation = self.base / dataset / "annotations-root/dataset/annotations"
            annotation.mkdir(parents=True)
            for name in ("episode_sam3_bboxes_from_dino_final.jsonl", "episode_gripper_state_bboxes_final.jsonl"):
                (annotation / name).touch()
            csv = self.base / dataset / "train.csv"
            csv.write_text("id,text,video_path\nA,prompt,clip.mp4\n")
            cache = self.base / dataset / "cache"
            cache.mkdir()
            meta = metadata(1)
            if dataset == "ROBOTWIN":
                meta["object_bbox_layout"] = "robotwin_top_384x320"
            (cache / "metadata.json").write_text(json.dumps(meta))
            (cache / "index.jsonl").write_text('{"row_idx": 0, "sample_id": "A"}\n')
            (cache / "dinov3_tokens_float16.pt").touch()
            self.env[f"DIDO_{dataset}_CSV"] = str(csv)
            self.env[f"DIDO_{dataset}_ANNOTATIONS"] = str(annotation.parents[1])
            self.env[f"DIDO_{dataset}_DINO_CACHE"] = str(cache)
            self.env[f"DIDO_{dataset}_FT_CKPT"] = str(checkpoint)
            self.env[f"DIDO_{dataset}_DMD_CKPT"] = str(checkpoint)

    def test_cpu_imports_do_not_import_torch(self):
        for name in ("video_runtime", "run", "train", "train_robot_finetune"):
            importlib.import_module(name)
        self.assertNotIn("torch", sys.modules)

    def test_formal_training_configs_resolve_from_another_cwd(self):
        with patch.dict(os.environ, self.env, clear=True):
            for (dataset, stage), path in FORMAL_CONFIGS.items():
                self.assertEqual(Path(path).name, f"{dataset}_{stage}.yaml")
                config = load_config(ROOT / path)
                check_training_assets(config)
                self.assertEqual(Path(config.logdir), self.base / "outputs" / f"{dataset}_{stage}")
                self.assertEqual(config.num_frames, 33)
                self.assertEqual(config.model_kwargs.object_dino_dim, 1024)

    def test_libero_export_prompt_styles(self):
        from scripts.robot.export_object_gripper_v2_full import format_prompt, parse_args

        task = "pick up the cup"
        prefixed = "A video recorded from a robot's point of view executing the following instruction: " + task
        with patch.object(sys, "argv", ["export"]):
            self.assertEqual(parse_args().prompt_style, "raw")
        for style in ("dido_template", "fastwam_template", "raw"):
            with self.subTest(style=style), patch.object(sys, "argv", ["export", "--prompt-style", style]):
                self.assertEqual(parse_args().prompt_style, style)
                self.assertEqual(format_prompt("  " + task + " ", style), task if style == "raw" else prefixed)
                self.assertEqual(format_prompt(prefixed, style), prefixed)

    def test_missing_model_root_has_no_cwd_fallback(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(AssetError, "DIDO_WAN_MODELS_ROOT"):
                model_directory("Wan2.2-TI2V-5B")

    def test_inference_does_not_require_training_data_or_logging(self):
        with patch.dict(os.environ, {}, clear=True):
            for path in FORMAL_CONFIGS.values():
                config = inference_config(ROOT / path)
                self.assertNotIn("data_path", config)
                self.assertNotIn("wandb_key", config)
                self.assertEqual(config.num_frames, 33)

    def test_direct_train_preflight_exits_without_torch(self):
        child = (
            "import sys,runpy;"
            "sys.path.insert(0,sys.argv.pop(1));"
            "sys.argv[0]=sys.argv.pop(1);"
            "import importlib.abc;"
            "\nclass Block(importlib.abc.MetaPathFinder):\n"
            " def find_spec(self,name,path=None,target=None):\n"
            "  if name.split('.')[0] in ('torch','wandb','trainer'): raise RuntimeError('heavy import during preflight')\n"
            "sys.meta_path.insert(0,Block());"
            "runpy.run_path(sys.argv[0],run_name='__main__')"
        )
        entry = ROOT / "train_robot_finetune.py"
        result = subprocess.run(
            [sys.executable, "-B", "-c", child, str(ROOT), str(entry),
             "--config_path", str(ROOT / FORMAL_CONFIGS[("libero", "ft")]), "--check-assets"],
            executable=sys.executable, env=self.env, cwd=self.base,
            capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("preflight passed", result.stdout)
        self.assertNotIn("heavy import", result.stderr)
        self.assertNotIn("torch", sys.modules)

    def test_missing_data_is_caught_before_model_imports(self):
        result = subprocess.run(
            [sys.executable, "-B", str(ROOT / "scripts/robot/build_object_gripper_v2_dinov3_cache.py")],
            env={k: v for k, v in self.env.items() if not k.startswith("DIDO_")},
            cwd=self.base, capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("--csv or DIDO_LIBERO_CSV", result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def test_csv_relative_paths_use_csv_parent(self):
        csv = self.base / "dataset/train.csv"
        self.assertEqual(resolve_csv_path("clips/clip.mp4", csv), str(csv.parent / "clips/clip.mp4"))
        self.assertEqual(resolve_csv_path("/absolute/clip.mp4", csv), "/absolute/clip.mp4")

    def test_bad_cache_metadata_fails_preflight(self):
        cache = Path(self.env["DIDO_LIBERO_DINO_CACHE"])
        (cache / "metadata.json").write_text(json.dumps(metadata(1, normalized=False)))
        with patch.dict(os.environ, self.env, clear=True):
            config = load_config(ROOT / FORMAL_CONFIGS[("libero", "ft")])
            with self.assertRaisesRegex(AssetError, "token_layernorm"):
                check_training_assets(config)

    def test_same_length_reordered_cache_fails_formal_preflight(self):
        cache = Path(self.env["DIDO_LIBERO_DINO_CACHE"])
        (cache / "index.jsonl").write_text('{"row_idx": 0, "sample_id": "B"}\n')
        with patch.dict(os.environ, self.env, clear=True):
            config = load_config(ROOT / FORMAL_CONFIGS[("libero", "ft")])
            with self.assertRaisesRegex(AssetError, "sample_id mismatch at row 0"):
                check_training_assets(config)

    def test_logging_redaction_preserves_numeric_token_fields(self):
        from omegaconf import OmegaConf
        config = OmegaConf.create({"wandb_key": "${oc.env:UNSET_TEST_SECRET}",
                                  "model_kwargs": {"object_dino_tokens": 17}, "lr": 3e-6})
        safe = logging_config(config)
        self.assertNotIn("wandb_key", safe)
        self.assertEqual(safe["model_kwargs"]["object_dino_tokens"], 17)
        self.assertEqual(safe["lr"], 3e-6)

    def test_merge_only_does_not_require_dino_model(self):
        with patch.dict(os.environ, self.env, clear=True):
            args = data_preflight("build_object_gripper_v2_dinov3_cache_sharded.py",
                                  ["--merge-only", "--output-dir", str(self.base / "cache")])
            self.assertNotIn("--model-path", args)


if __name__ == "__main__":
    unittest.main()
