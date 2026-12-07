from pathlib import Path
import tempfile
import unittest

from dido.trainer import Wan22Trainer


class _CheckpointModel:
    def __init__(self):
        self.loads = []

    def load_checkpoint(self, path, optimizer=None):
        self.loads.append((path, optimizer))


def _trainer(resume: Path):
    trainer = Wan22Trainer.__new__(Wan22Trainer)
    trainer.resume = str(resume)
    trainer.model = _CheckpointModel()
    trainer.training_state_loads = []
    trainer.load_training_state = trainer.training_state_loads.append
    return trainer


class CheckpointLoadingTest(unittest.TestCase):
    def test_weight_checkpoint_loads_before_prepare_only(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            checkpoint = Path(tmp_dir) / "weights.pt"
            checkpoint.touch()
            trainer = _trainer(checkpoint)

            trainer._load_weight_checkpoint_before_prepare()
            trainer._resume_training_state_after_prepare()

            self.assertEqual(trainer.model.loads, [(str(checkpoint), None)])
            self.assertEqual(trainer.training_state_loads, [])

    def test_training_state_loads_after_prepare_only(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            state_dir = Path(tmp_dir) / "state"
            state_dir.mkdir()
            trainer = _trainer(state_dir)

            trainer._load_weight_checkpoint_before_prepare()
            trainer._resume_training_state_after_prepare()

            self.assertEqual(trainer.model.loads, [])
            self.assertEqual(trainer.training_state_loads, [str(state_dir)])

    def test_missing_resume_path_fails_before_prepare(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            trainer = _trainer(Path(tmp_dir) / "missing.pt")

            with self.assertRaises(FileNotFoundError):
                trainer._load_weight_checkpoint_before_prepare()


if __name__ == "__main__":
    unittest.main()
