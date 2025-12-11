"""Feature extraction module."""

from .extractors import FeatureExtractor
from .tfidf_features import TfidfFeatureExtractor
from .metadata_features import MetadataFeatureExtractor

__all__ = [
    'FeatureExtractor',
    'TfidfFeatureExtractor',
    'MetadataFeatureExtractor',
]
