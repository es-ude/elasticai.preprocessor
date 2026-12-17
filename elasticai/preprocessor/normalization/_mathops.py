from abc import ABC, abstractmethod
from importlib.util import find_spec
from typing import Any

import numpy as np


class MathOperations(ABC):
    """Interface for the array operations of the normalization. All reductions run along the last axis and keep
    it (length 1), so the result can be used directly with the input array."""

    @abstractmethod
    def is_array(self, x: Any) -> bool:
        """Checking if x is an array of this library"""
        ...

    @abstractmethod
    def from_numpy(self, x: np.ndarray) -> Any:
        """Converting a numpy array into an array of this library"""
        ...

    @abstractmethod
    def abs(self, x: Any) -> Any: ...

    @abstractmethod
    def nonzero(self, x: Any) -> Any:
        """Replacing zeros by one, for dividing by a scale value"""
        ...

    @abstractmethod
    def max(self, x: Any) -> Any: ...

    @abstractmethod
    def min(self, x: Any) -> Any: ...

    @abstractmethod
    def mean(self, x: Any) -> Any: ...

    @abstractmethod
    def std(self, x: Any) -> Any:
        """Standard deviation of the population (divided by N)"""
        ...

    @abstractmethod
    def median(self, x: Any) -> Any:
        """Median, with an even number of values the mean of both middle values"""
        ...

    @abstractmethod
    def norm(self, x: Any) -> Any:
        """Euclidean norm"""
        ...


class NumpyOperations(MathOperations):
    """Array operations with numpy (default)"""

    def is_array(self, x: Any) -> bool:
        return isinstance(x, np.ndarray)

    def from_numpy(self, x: np.ndarray) -> np.ndarray:
        return x

    def abs(self, x: np.ndarray) -> np.ndarray:
        return np.abs(x)

    def nonzero(self, x: np.ndarray) -> np.ndarray:
        return np.where(x == 0, 1, x)

    def max(self, x: np.ndarray) -> np.ndarray:
        return np.max(x, axis=-1, keepdims=True)

    def min(self, x: np.ndarray) -> np.ndarray:
        return np.min(x, axis=-1, keepdims=True)

    def mean(self, x: np.ndarray) -> np.ndarray:
        return np.mean(x, axis=-1, keepdims=True)

    def std(self, x: np.ndarray) -> np.ndarray:
        return np.std(x, axis=-1, keepdims=True)

    def median(self, x: np.ndarray) -> np.ndarray:
        return np.median(x, axis=-1, keepdims=True)

    def norm(self, x: np.ndarray) -> np.ndarray:
        return np.linalg.norm(x, axis=-1, keepdims=True)


class TorchOperations(MathOperations):
    """Array operations with torch tensors. torch is not a dependency of the preprocessor, it has to be
    installed separately (e.g. `pip install elasticai.preprocessor[torch]`)."""

    def __init__(self) -> None:
        if not self.is_available():
            raise ImportError(
                "TorchOperations needs torch: install it, e.g. with `pip install elasticai.preprocessor[torch]`"
            )
        import torch

        self._torch = torch

    @staticmethod
    def is_available() -> bool:
        """Checking if torch is installed"""
        return find_spec("torch") is not None

    def is_array(self, x: Any) -> bool:
        return isinstance(x, self._torch.Tensor)

    def from_numpy(self, x: np.ndarray) -> Any:
        return self._torch.from_numpy(x)

    def abs(self, x: Any) -> Any:
        return self._torch.abs(x)

    def nonzero(self, x: Any) -> Any:
        return self._torch.where(x == 0, self._torch.ones_like(x), x)

    def max(self, x: Any) -> Any:
        return self._torch.amax(x, dim=-1, keepdim=True)

    def min(self, x: Any) -> Any:
        return self._torch.amin(x, dim=-1, keepdim=True)

    def mean(self, x: Any) -> Any:
        return self._torch.mean(x, dim=-1, keepdim=True)

    def std(self, x: Any) -> Any:
        return self._torch.std(x, dim=-1, correction=0, keepdim=True)

    def median(self, x: Any) -> Any:
        # torch.median takes the lower middle value, the quantile interpolates like numpy
        return self._torch.quantile(x, 0.5, dim=-1, keepdim=True)

    def norm(self, x: Any) -> Any:
        return self._torch.linalg.vector_norm(x, dim=-1, keepdim=True)
