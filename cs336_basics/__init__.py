import importlib.metadata

from .embedding import Embedding
from .functional import silu
from .linear import Linear
from .swiglu import SwiGLU

try:
    __version__ = importlib.metadata.version("cs336_basics")
except importlib.metadata.PackageNotFoundError:
    pass

__all__ = ["Embedding", "Linear", "SwiGLU", "silu"]
