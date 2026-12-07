import unittest

import torch

from dido.models.wan22.mot import (
    dynamic_block_refine_pool_video_kv_for_action,
    dynamic_block_refine_pool_video_kv_layers_for_action,
)


class BatchedDynamicPoolTest(unittest.TestCase):
    def test_matches_independent_layer_pooling_exactly(self):
        torch.manual_seed(7)
        dynamic_region = {
            "name": "main_core",
            "row_start": 1,
            "row_end": 7,
            "col_start": 1,
            "col_end": 7,
            "base_pool_hw": (3, 3),
            "topk_blocks": 3,
        }
        fixed_regions = (
            {"name": "main_top", "row_start": 0, "row_end": 1, "col_start": 0, "col_end": 7, "pool_hw": (1, 1)},
            {"name": "main_left", "row_start": 1, "row_end": 7, "col_start": 0, "col_end": 1, "pool_hw": (1, 1)},
            {"name": "wrist", "row_start": 0, "row_end": 7, "col_start": 7, "col_end": 14, "pool_hw": (3, 4)},
        )
        layers, batch, frames, dim = 3, 2, 3, 8
        object_tokens, grid_hw = 29, (7, 14)
        seq_len = object_tokens + frames * grid_hw[0] * grid_hw[1]
        k_layers = torch.randn(layers, batch, seq_len, dim)
        v_layers = torch.randn_like(k_layers)

        expected = [
            dynamic_block_refine_pool_video_kv_for_action(
                k_layers[layer_idx],
                v_layers[layer_idx],
                object_token_count=object_tokens,
                num_frames=frames,
                grid_hw=grid_hw,
                dynamic_refine_region=dynamic_region,
                future_pool_regions=fixed_regions,
            )
            for layer_idx in range(layers)
        ]
        actual_k, actual_v, actual_meta = dynamic_block_refine_pool_video_kv_layers_for_action(
            k_layers,
            v_layers,
            object_token_count=object_tokens,
            num_frames=frames,
            grid_hw=grid_hw,
            dynamic_refine_region=dynamic_region,
            future_pool_regions=fixed_regions,
        )

        self.assertTrue(torch.equal(actual_k, torch.stack([result[0] for result in expected])))
        self.assertTrue(torch.equal(actual_v, torch.stack([result[1] for result in expected])))
        self.assertEqual(actual_meta, expected[0][2])
        self.assertTrue(all(result[2] == actual_meta for result in expected))

    def test_framewise_selection_keeps_shape_and_can_change_per_frame(self):
        dynamic_region = {
            "name": "main_core",
            "row_start": 1,
            "row_end": 7,
            "col_start": 1,
            "col_end": 7,
            "base_pool_hw": (3, 3),
            "topk_blocks": 1,
        }
        fixed_regions = (
            {"name": "main_top", "row_start": 0, "row_end": 1, "col_start": 0, "col_end": 7, "pool_hw": (1, 1)},
            {"name": "main_left", "row_start": 1, "row_end": 7, "col_start": 0, "col_end": 1, "pool_hw": (1, 1)},
            {"name": "wrist", "row_start": 0, "row_end": 7, "col_start": 7, "col_end": 14, "pool_hw": (3, 4)},
        )
        object_tokens, frames, grid_hw, dim = 29, 3, (7, 14), 4
        seq_len = object_tokens + frames * grid_hw[0] * grid_hw[1]
        k = torch.randn(1, seq_len, dim)
        v = torch.zeros_like(k)
        video_v = v[:, object_tokens:].reshape(1, frames, *grid_hw, dim)
        # Put the strongest motion in different 2x2 blocks for the two future frames.
        video_v[:, 1, 1:3, 1:3] = 10.0
        video_v[:, 2, 5:7, 5:7] = 20.0
        v = v.clone()
        v[:, object_tokens:] = video_v.reshape(1, frames * grid_hw[0] * grid_hw[1], dim)

        shared_k, shared_v, shared_meta = dynamic_block_refine_pool_video_kv_for_action(
            k,
            v,
            object_token_count=object_tokens,
            num_frames=frames,
            grid_hw=grid_hw,
            dynamic_refine_region=dynamic_region,
            future_pool_regions=fixed_regions,
            selection_mode="trajectory_shared",
        )
        framewise_k, framewise_v, framewise_meta = dynamic_block_refine_pool_video_kv_for_action(
            k,
            v,
            object_token_count=object_tokens,
            num_frames=frames,
            grid_hw=grid_hw,
            dynamic_refine_region=dynamic_region,
            future_pool_regions=fixed_regions,
            selection_mode="framewise",
        )
        self.assertEqual(shared_k.shape, framewise_k.shape)
        self.assertEqual(shared_v.shape, framewise_v.shape)
        self.assertEqual(shared_meta["merged_seq_len"], framewise_meta["merged_seq_len"])
        self.assertEqual(shared_meta["mode"], "region_aware_dynamic_block_refine_pool")
        self.assertEqual(framewise_meta["mode"], "framewise_dynamic_block_refine_pool")
        self.assertFalse(torch.equal(shared_v, framewise_v))


if __name__ == "__main__":
    unittest.main()
