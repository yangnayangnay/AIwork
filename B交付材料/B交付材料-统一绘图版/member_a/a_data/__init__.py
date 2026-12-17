"""Member A hand-off: environment check, fixed data split, unified loaders."""

from importlib import import_module

__all__ = [
    "CatDogDataset",
    "build_dataloaders",
    "load_mini_batch",
    "load_splits",
    "preprocess_single",
    "check_environment",
]


def __getattr__(name: str):
    """Lazy exports keep `python -m a_data.data_loader` warning-free."""
    if name == "check_environment":
        return import_module(".env_check", __name__).collect
    if name in {
        "CatDogDataset",
        "build_dataloaders",
        "load_mini_batch",
        "load_splits",
        "preprocess_single",
    }:
        return getattr(import_module(".data_loader", __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
