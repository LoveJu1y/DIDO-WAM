"""CPU cache contract tests; no torch imports or model/tensor files are read."""

import argparse
import ast
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from video_cache import check_cache_assets, compatible_cache_metadata, validate_cache_index


def metadata(rows=2, *, normalized=True):
    return {
        "token_layernorm": normalized, "token_norm": "model.norm" if normalized else "none",
        "layers": [6, 12, 18, 24], "token_format": "cls_plus_patch_no_register",
        "crop_size": 64, "bbox_expand": 1.25, "hidden_size": 1024,
        "num_register_tokens_skipped": 4, "dtype": "float16",
        "shape": [rows, 4, 17, 1024], "num_cached_rows": rows,
    }


def live_functions(filename, names, namespace):
    """Execute the release's merge control flow with CPU tensor I/O doubles."""
    tree = ast.parse((ROOT / "scripts/robot" / filename).read_text())
    tree.body = [ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)] + [
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    exec(compile(ast.fix_missing_locations(tree), filename, "exec"), namespace)
    return namespace


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.csv = self.base / "train.csv"
        self.index = self.base / "index.jsonl"
        self.rows = [
            {"id": label, "dataset_name": "dataset", "episode_index": i, "start_step": 0}
            for i, label in enumerate(("A", "B"))
        ]
        self.records = [
            {"row_idx": i, "sample_id": row["id"], **{k: row[k] for k in ("dataset_name", "episode_index", "start_step")}}
            for i, row in enumerate(self.rows)
        ]
        self.write_inputs()

    def write_inputs(self):
        with self.csv.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(self.rows[0]))
            writer.writeheader()
            writer.writerows(self.rows)
        self.index.write_text("".join(json.dumps(row) + "\n" for row in self.records))

    def test_historical_libero_and_robotwin_schema_positive(self):
        for layout in (None, "robotwin_top_384x320"):
            meta = metadata()
            if layout:
                meta["object_bbox_layout"] = layout
            (self.base / "metadata.json").write_text(json.dumps(meta))
            (self.base / "dinov3_tokens_float16.pt").touch()
            self.assertEqual(check_cache_assets(self.csv, self.base, expected_layout=layout), meta)
        self.assertEqual(compatible_cache_metadata([metadata(), metadata()])["object_bbox_layout"], "libero_left_half")

    def test_same_length_reordered_csv_rejected(self):
        self.rows.reverse()
        self.write_inputs()
        with self.assertRaisesRegex(ValueError, "sample_id mismatch at row 0"):
            validate_cache_index(self.csv, self.index, metadata())

    def test_episode_identity_rejected_even_with_same_sample_id(self):
        self.records[0]["episode_index"] = 99
        self.write_inputs()
        with self.assertRaisesRegex(ValueError, "dataset/episode/start identity"):
            validate_cache_index(self.csv, self.index, metadata())

    def test_duplicate_out_of_order_and_truncated_indexes_rejected(self):
        original = [dict(row) for row in self.records]
        for records in ([original[0], original[0]], original[::-1], original[:1], original + [original[0]]):
            self.records = records
            self.write_inputs()
            with self.assertRaisesRegex(ValueError, "row_idx mismatch|row count mismatch"):
                validate_cache_index(self.csv, self.index, metadata())

    def test_incompatible_merge_schemas_rejected(self):
        variants = {
            "token_layernorm": metadata(normalized=False),
            "token_norm": {**metadata(), "token_norm": "layer_norm_no_affine"},
            "layers": {**metadata(), "layers": [5, 11, 17, 23]},
            "crop_size": {**metadata(), "crop_size": 80},
            "bbox_expand": {**metadata(), "bbox_expand": 1.5},
            "object_bbox_layout": {**metadata(), "object_bbox_layout": "robotwin_top_384x320"},
            "token_format": {**metadata(), "token_format": "unknown"},
        }
        for field, other in variants.items():
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                compatible_cache_metadata([metadata(), other])

    def test_contradictory_normalization_and_missing_provenance_rejected(self):
        for meta in (
            {**metadata(), "token_norm": "none"},
            {**metadata(), "token_layernorm": "true"},
            {key: value for key, value in metadata().items() if key != "crop_size"},
        ):
            with self.assertRaises(ValueError):
                compatible_cache_metadata([meta])

    def test_raw_inputs_remain_raw(self):
        schema = compatible_cache_metadata([metadata(normalized=False), metadata(normalized=False)])
        self.assertIs(schema["token_layernorm"], False)
        self.assertEqual(schema["token_norm"], "none")

    def test_both_live_mergers_reject_mismatch_before_tensor_read(self):
        load = Mock(side_effect=AssertionError("tensor read before schema rejection"))
        base = self.base / "base"
        extra = self.base / "extra"
        for root, meta in ((base, metadata()), (extra, metadata(normalized=False))):
            root.mkdir()
            (root / "metadata.json").write_text(json.dumps(meta))
        args = argparse.Namespace(csv=self.csv, base_cache=base, extra_cache=extra,
                                  output_dir=self.base / "out", overwrite=False)
        scope = live_functions("merge_object_gripper_v2_dinov3_cache.py", {"main"}, {
            "parse_args": lambda: args, "json": json, "compatible_cache_metadata": compatible_cache_metadata,
            "load_cache": load,
        })
        with self.assertRaisesRegex(ValueError, "token_layernorm"):
            scope["main"]()
        self.assertFalse(args.output_dir.exists())
        args.dtype, args.max_samples, args.num_shards = "float16", 0, 2
        args.output_dir.mkdir()
        (args.output_dir / "shards").mkdir()
        scope = live_functions("build_object_gripper_v2_dinov3_cache_sharded.py",
                               {"merge_shards", "shard_prefix", "shard_paths"}, {
            "json": json, "compatible_cache_metadata": compatible_cache_metadata,
            "torch": argparse.Namespace(load=load),
            "selected_row_indices": lambda *_: (2, [0, 1]),
        })
        for i in range(2):
            paths = scope["shard_paths"](args.output_dir, scope["shard_prefix"](i, 2), "float16")
            paths[0].touch()
            paths[1].touch()
            paths[2].write_text(json.dumps(metadata(1, normalized=i == 0)))
        with self.assertRaisesRegex(ValueError, "token_layernorm"):
            scope["merge_shards"](args)
        load.assert_not_called()

    def test_live_shard_merge_default_flags_preserve_raw_metadata_and_values(self):
        import numpy as np

        class Tensor:
            def __init__(self, data):
                self.data = data
                self.shape, self.dtype = data.shape, data.dtype

            def __getitem__(self, index):
                return Tensor(self.data[index])

            def __setitem__(self, index, value):
                self.data[index] = value

            def __bool__(self):
                return bool(self.data)

            def __invert__(self):
                return Tensor(~self.data)

            def copy_(self, other):
                self.data[...] = other.data

            def flatten(self):
                return Tensor(self.data.flatten())

            def tolist(self):
                return self.data.tolist()

        tensors, saved = {}, {}
        torch = argparse.Namespace(
            bool=np.bool_, zeros=lambda n, dtype: Tensor(np.zeros(n, dtype=dtype)),
            empty=lambda shape, dtype, device="cpu": Tensor(np.empty(shape, dtype=dtype)),
            load=lambda path, **_: tensors[path],
            save=lambda tensor, path: saved.update({path: tensor}),
            nonzero=lambda tensor, **_: Tensor(np.argwhere(tensor.data)),
        )
        args = argparse.Namespace(csv=self.csv, max_samples=0, output_dir=self.base / "out",
                                  dtype="float16", overwrite=False, num_shards=2,
                                  no_token_layernorm=False, layers=[1], crop_size=999)
        scope = live_functions("build_object_gripper_v2_dinov3_cache_sharded.py",
                               {"merge_shards", "shard_prefix", "shard_paths", "load_index"}, {
            "json": json, "torch": torch, "compatible_cache_metadata": compatible_cache_metadata,
            "selected_row_indices": lambda *_: (2, [0, 1]),
            "write_json": lambda path, value: path.write_text(json.dumps(value)),
        })
        (args.output_dir / "shards").mkdir(parents=True)
        for i in range(2):
            paths = scope["shard_paths"](args.output_dir, scope["shard_prefix"](i, 2), "float16")
            paths[0].touch()
            tensors[paths[0]] = Tensor(np.full((1, 4, 17, 1024), i + 3, dtype=np.float16))
            paths[1].write_text(json.dumps(self.records[i]) + "\n")
            paths[2].write_text(json.dumps(metadata(1, normalized=False)))
        scope["merge_shards"](args)
        merged_meta = json.loads((args.output_dir / "metadata.json").read_text())
        self.assertIs(merged_meta["token_layernorm"], False)
        self.assertEqual(merged_meta["token_norm"], "none")
        self.assertEqual(merged_meta["layers"], [6, 12, 18, 24])
        self.assertEqual(merged_meta["crop_size"], 64)
        output = saved[args.output_dir / "dinov3_tokens_float16.pt"].data
        self.assertTrue(np.all(output[0] == 3))
        self.assertTrue(np.all(output[1] == 4))
        self.assertEqual(validate_cache_index(self.csv, args.output_dir / "index.jsonl", merged_meta), 2)
        base_cache, extra_cache = self.base / "base", self.base / "extra"
        cache_inputs = {}
        for i, cache in enumerate((base_cache, extra_cache)):
            cache.mkdir()
            meta = metadata(1, normalized=False)
            (cache / "metadata.json").write_text(json.dumps(meta))
            cache_inputs[cache] = (
                Tensor(np.full((1, 4, 17, 1024), i + 3, dtype=np.float16)),
                meta, {("dataset", i, 0): 0},
            )
        args = argparse.Namespace(csv=self.csv, base_cache=base_cache, extra_cache=extra_cache,
                                  output_dir=self.base / "merged", overwrite=False)
        scope = live_functions("merge_object_gripper_v2_dinov3_cache.py",
                               {"main", "read_rows", "sample_key_from_row"}, {
            "json": json, "csv": csv, "torch": torch, "parse_args": lambda: args,
            "compatible_cache_metadata": compatible_cache_metadata,
            "load_cache": lambda path: cache_inputs[path],
        })
        scope["main"]()
        merged_meta = json.loads((args.output_dir / "metadata.json").read_text())
        self.assertIs(merged_meta["token_layernorm"], False)
        self.assertEqual(merged_meta["token_norm"], "none")
        output = saved[args.output_dir / "dinov3_tokens_float16.pt"].data
        self.assertTrue(np.all(output[0] == 3))
        self.assertTrue(np.all(output[1] == 4))
        self.assertEqual(validate_cache_index(self.csv, args.output_dir / "index.jsonl", merged_meta), 2)


if __name__ == "__main__":
    unittest.main()
