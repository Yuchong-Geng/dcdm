"""Public model names, loaded on demand to avoid unrelated optional imports."""

from importlib import import_module


_MODEL_MODULES = {
    "AutoencoderKL": "autoencoder",
    "DCDM": "dcdm",
    "DDPM": "ddpm",
    "LatentDiffusion": "ddpm",
    "LDCD": "ldcd",
    "EvalClassifier": "eval_classifier",
}

__all__ = list(_MODEL_MODULES)


def __getattr__(name):
    if name not in _MODEL_MODULES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    model = getattr(import_module(f".{_MODEL_MODULES[name]}", __name__), name)
    globals()[name] = model
    return model
