from importlib import import_module


_MODULES = {
    "BidirectionalTrainingPipeline": ".bidirectional_training",
    "SelfForcingTrainingPipeline": ".self_forcing_training",
    "Wan22FewstepInferencePipeline": ".wan22_fewstep_inference",
}
__all__ = list(_MODULES)


def __getattr__(name):
    if name not in _MODULES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(_MODULES[name], __name__), name)
