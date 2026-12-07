__all__ = ["DMD"]


def __getattr__(name):
    if name == "DMD":
        from .dmd import DMD
        return DMD
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
