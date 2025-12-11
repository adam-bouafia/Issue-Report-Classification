"""Base classifier interface."""

from abc import ABC, abstractmethod
import numpy as np
from numpy.typing import NDArray


class BaseClassifier(ABC):
    """Abstract base for all classifiers."""
    
    @abstractmethod
    def fit(self, X: NDArray[np.float64], y: NDArray[np.int32]) -> 'BaseClassifier':
        """Train the model."""
        pass
    
    @abstractmethod
    def predict(self, X: NDArray[np.float64]) -> NDArray[np.int32]:
        """Make predictions."""
        pass
    
    def predict_proba(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        """Predict class probabilities."""
        raise NotImplementedError("Probabilities not supported")
