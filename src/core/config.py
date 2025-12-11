"""Configuration constants for the classification system."""

from dataclasses import dataclass
from typing import Tuple


@dataclass
class FeatureConfig:
    """Feature extraction configuration."""
    
    max_tfidf_features: int = 5000
    ngram_range: Tuple[int, int] = (1, 3)
    use_metadata: bool = True
    use_embeddings: bool = False


@dataclass
class ModelConfig:
    """Model training configuration."""
    
    random_state: int = 42
    cv_folds: int = 5
    test_size: float = 0.2


@dataclass
class PathConfig:
    """File path configuration."""
    
    train_data: str = 'data/raw/issues_train.csv'
    test_data: str = 'data/raw/issues_test.csv'
    output_dir: str = 'output'
    models_dir: str = 'models/saved'


DEFAULT_FEATURE_CONFIG = FeatureConfig()
DEFAULT_MODEL_CONFIG = ModelConfig()
DEFAULT_PATH_CONFIG = PathConfig()
