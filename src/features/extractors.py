"""Base feature extraction interface."""

from abc import ABC, abstractmethod
import pandas as pd
from scipy.sparse import csr_matrix
from typing import Tuple, List


class FeatureExtractor(ABC):
    """Abstract base for feature extractors."""
    
    @abstractmethod
    def fit(self, df: pd.DataFrame) -> 'FeatureExtractor':
        """Learn feature parameters."""
        pass
    
    @abstractmethod
    def transform(self, df: pd.DataFrame) -> csr_matrix:
        """Extract features."""
        pass
    
    def fit_transform(self, df: pd.DataFrame) -> csr_matrix:
        """Fit and transform."""
        self.fit(df)
        return self.transform(df)
    
    @abstractmethod
    def get_feature_names(self) -> List[str]:
        """Get feature names."""
        pass
