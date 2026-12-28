"""TorchScript Lite + Metal runtime for iOS (PyTorch v2.8.0 LibTorch-Lite)."""
from ._torch_ios import Module, load, parse_device, __version__

__all__ = ["load", "Module", "parse_device", "__version__"]
