__all__ = ["Wan22ScoreDistillationTrainer"]


def __getattr__(name):
    if name == "Wan22ScoreDistillationTrainer":
        from .wan22_distillation import Trainer
        return Trainer
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
