import unittest

import torch

from dido.models.wan22.helpers.loader import (
    _normalize_dit_override_key,
    _unwrap_dit_override_state,
)


class Wan22LoaderCheckpointKeyTest(unittest.TestCase):
    def test_normalizes_leading_and_embedded_wrapper_segments(self):
        key = "model.blocks.0._fsdp_wrapped_module.ffn._fsdp_wrapped_module.0.weight"

        normalized, stripped = _normalize_dit_override_key(key)

        self.assertEqual(normalized, "blocks.0.ffn.0.weight")
        self.assertEqual(stripped, {"model", "_fsdp_wrapped_module"})

    def test_preserves_unwrapped_model_key(self):
        key = "blocks.0.self_attn.q.weight"

        normalized, stripped = _normalize_dit_override_key(key)

        self.assertEqual(normalized, key)
        self.assertEqual(stripped, set())

    def test_unwrap_rejects_duplicate_after_normalization(self):
        state = {
            "model.blocks.0.ffn.0.weight": torch.ones(1),
            "model.blocks.0._fsdp_wrapped_module.ffn.0.weight": torch.zeros(1),
        }

        with self.assertRaisesRegex(ValueError, "duplicate key"):
            _unwrap_dit_override_state(state, "checkpoint.pt")


if __name__ == "__main__":
    unittest.main()
