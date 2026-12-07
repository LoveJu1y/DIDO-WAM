"""CPU-only boundary tests; no pretrained assets or simulator required."""

import copy
from pathlib import Path
import tempfile
import unittest

import torch
from omegaconf import OmegaConf

from dido.policy_release import (
    load_complete_policy_checkpoint,
    load_evaluation_checkpoint,
    verify_one_video_two_actions,
)


class TinyMoT(torch.nn.Linear):
    def prefill_video_cache(self, **kwargs):
        return {"video_tokens": torch.zeros(1), "kv_cache": [{"k": torch.zeros(1)}]}


class TinyVideo:
    def pre_dit(self, **kwargs):
        return None


class TinyPolicy:
    def __init__(self):
        self.mot = TinyMoT(2, 2)
        self.proprio_encoder = torch.nn.Linear(2, 2)
        self.video_expert = TinyVideo()
        self.legacy_calls = 0

    def load_checkpoint(self, path):
        self.legacy_calls += 1

    def _predict_action_noise_with_cache(self, **kwargs):
        return torch.zeros(1)

    def infer_action(self, num_inference_steps=20):
        self.video_expert.pre_dit(timestep=torch.tensor([1000.0]))
        cache = self.mot.prefill_video_cache()["kv_cache"]
        for _ in range(num_inference_steps):
            self._predict_action_noise_with_cache(video_kv_cache=cache)
        return {"action": torch.zeros(1)}


class ReleaseBoundaries(unittest.TestCase):
    def setUp(self):
        # Keep all temporary writes within the owned policy directory.
        self.tmp = tempfile.TemporaryDirectory(
            prefix=".release-cpu-", dir=Path(__file__).resolve().parents[1]
        )
        self.path = Path(self.tmp.name) / "candidate.pt"
        self.model = TinyPolicy()
        self.payload = {
            "mot": copy.deepcopy(self.model.mot.state_dict()),
            "proprio_encoder": copy.deepcopy(self.model.proprio_encoder.state_dict()),
            "step": 123,
        }

    def tearDown(self):
        self.tmp.cleanup()

    def save(self, payload):
        torch.save(payload, self.path)

    def test_complete_checkpoint_exact_restore(self):
        self.save(self.payload)
        with torch.no_grad():
            self.model.mot.weight.zero_()
            self.model.proprio_encoder.weight.zero_()
        self.assertEqual(load_complete_policy_checkpoint(self.model, self.path), 123)
        for name in ("mot", "proprio_encoder"):
            for key, tensor in getattr(self.model, name).state_dict().items():
                self.assertTrue(torch.equal(tensor, self.payload[name][key]))

    def test_reject_legacy_missing_proprio_and_bad_shapes_before_mutation(self):
        invalid = [
            {"dit": self.payload["mot"]},
            {"mot": self.payload["mot"]},
            {**self.payload, "proprio_encoder": {"weight": torch.zeros(3, 3), "bias": torch.zeros(2)}},
            {**self.payload, "mot": {**self.payload["mot"], "extra": torch.zeros(1)}},
        ]
        for payload in invalid:
            with self.subTest(keys=list(payload)):
                self.save(payload)
                before = copy.deepcopy(self.model.mot.state_dict())
                with self.assertRaises(ValueError):
                    load_complete_policy_checkpoint(self.model, self.path)
                for key, value in before.items():
                    self.assertTrue(torch.equal(value, self.model.mot.state_dict()[key]))

    def test_missing_checkpoint_rejected(self):
        with self.assertRaises(FileNotFoundError):
            load_complete_policy_checkpoint(self.model, self.path)

    def test_legacy_evaluation_still_uses_legacy_loader(self):
        load_evaluation_checkpoint(self.model, "legacy", OmegaConf.create({}))
        self.assertEqual(self.model.legacy_calls, 1)

    def test_opt_in_loader_guards_each_request(self):
        self.save(self.payload)
        cfg = OmegaConf.create({"policy_release": {"enabled": True}})
        load_evaluation_checkpoint(self.model, self.path, cfg)
        self.model.infer_action(num_inference_steps=2)
        self.model.infer_action(num_inference_steps=2)
        with self.assertRaises(ValueError):
            self.model.infer_action()
        with self.assertRaises(ValueError):
            self.model.infer_action(num_inference_steps=1)
        self.assertEqual(self.model.legacy_calls, 0)

    def test_actual_call_counts_cache_identity_and_no_t0(self):
        with self.assertRaises(RuntimeError):
            with verify_one_video_two_actions(self.model):
                self.model.infer_action(num_inference_steps=1)
        with self.assertRaises(RuntimeError):
            with verify_one_video_two_actions(self.model):
                self.model.video_expert.pre_dit(timestep=torch.tensor([0.0]))
        with self.assertRaises(RuntimeError):
            with verify_one_video_two_actions(self.model):
                self.model.video_expert.pre_dit(timestep=torch.tensor([1000.0]))
                cache = self.model.mot.prefill_video_cache()["kv_cache"]
                self.model._predict_action_noise_with_cache(video_kv_cache=list(cache))
        with self.assertRaises(RuntimeError):
            with verify_one_video_two_actions(self.model):
                self.model.infer_action(num_inference_steps=3)
        with self.assertRaises(RuntimeError):
            with verify_one_video_two_actions(self.model):
                self.model.mot.prefill_video_cache()
                self.model.mot.prefill_video_cache()


if __name__ == "__main__":
    unittest.main(verbosity=2)
