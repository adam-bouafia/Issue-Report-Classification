"""
Metadata Feature Extraction for Issue Classification.

This module extracts metadata and keyword features from issue text,
complementing TF-IDF features with structural information.
"""

import pandas as pd
import numpy as np
from scipy.sparse import csr_matrix
from typing import List

from .extractors import FeatureExtractor


class MetadataFeatureExtractor(FeatureExtractor):
    """
    Extract metadata and structural features from issue text.
    
    Captures length, punctuation, code blocks, and keyword presence
    that can help identify issue types beyond text content alone.
    """
    
    def __init__(self) -> None:
        """
        Initialize the metadata extractor.
        
        Sets up storage for feature names.
        """
        # List to store names of extracted features
        self.feature_names: List[str] = []
    
    def fit(self, df: pd.DataFrame) -> 'MetadataFeatureExtractor':
        """
        Fit the extractor (no-op for metadata features).
        
        Metadata features don't require training, but we implement this
        to maintain consistent API with other feature extractors.
        
        Args:
            df: DataFrame with issue data (not used)
        
        Returns:
            self: The extractor instance for method chaining
        """
        # No fitting required for metadata - features are rule-based
        return self
    
    def transform(self, df: pd.DataFrame) -> csr_matrix:
        """
        Extract metadata features from issues.
        
        Args:
            df: DataFrame with 'title' and 'body' columns
        
        Returns:
            Sparse matrix of shape (n_samples, n_metadata_features)
            Features include text length, word counts, punctuation, keywords
        """
        # Extract all metadata features into a DataFrame
        features = self._extract_features(df)
        
        # Store feature names for later reference
        self.feature_names = features.columns.tolist()
        
        # Convert to sparse matrix format for consistency with TF-IDF
        return csr_matrix(features.values)
    
    def _extract_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Extract all metadata features from issues.
        
        Args:
            df: DataFrame with 'title' and 'body' columns
        
        Returns:
            DataFrame with metadata feature columns
        """
        # Initialize empty DataFrame for features
        features = pd.DataFrame()
        
        # Length features - character counts
        # fillna('') converts NaN to empty string before counting
        features['title_length'] = df['title'].fillna('').str.len()
        features['body_length'] = df['body'].fillna('').str.len()
        features['total_length'] = features['title_length'] + features['body_length']
        
        # Word count features - number of words
        # str.split() splits on whitespace, str.len() counts resulting words
        features['title_words'] = df['title'].fillna('').str.split().str.len()
        features['body_words'] = df['body'].fillna('').str.split().str.len()
        
        # Punctuation features - counts of special characters
        # Question marks often indicate questions
        features['question_marks'] = df['body'].fillna('').str.count(r'\?')
        
        # Exclamation marks can indicate urgency or emphasis
        features['exclamation_marks'] = df['body'].fillna('').str.count(r'!')
        
        # Code blocks (```) often appear in technical bug reports
        features['code_blocks'] = df['body'].fillna('').str.count('```')
        
        # URLs may appear in feature requests or bug reports with examples
        features['urls'] = df['body'].fillna('').str.count(r'https?://')
        
        # Add keyword-based features
        # axis=1 concatenates horizontally (adds columns)
        features = pd.concat([features, self._extract_keyword_features(df)], axis=1)
        
        return features
    
    def _extract_keyword_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Extract keyword presence features.
        
        Checks for presence of issue-type-specific keywords in text.
        
        Args:
            df: DataFrame with 'title' and 'body' columns
        
        Returns:
            DataFrame with binary keyword presence features
        """
        # Define keywords for each issue type
        # Bug keywords indicate error reports
        bug_keywords = ['error', 'bug', 'crash', 'fail', 'broken']
        
        # Feature keywords indicate enhancement requests
        feature_keywords = ['feature', 'enhancement', 'add', 'support']
        
        # Question keywords indicate user inquiries
        # r'\?' is the escaped regex for question mark
        question_keywords = ['how', 'what', 'why', r'\?']
        
        # Combine title and body, convert to lowercase
        # Lower case ensures case-insensitive keyword matching
        combined = (df['title'] + ' ' + df['body']).str.lower().fillna('')
        
        # Initialize features DataFrame
        features = pd.DataFrame()
        
        # Check if text contains any bug keywords
        # '|'.join creates regex pattern: 'error|bug|crash|fail|broken'
        # str.contains returns True/False, astype(int) converts to 1/0
        features['has_bug_keywords'] = combined.str.contains('|'.join(bug_keywords), regex=True).astype(int)
        
        # Check if text contains any feature keywords
        features['has_feature_keywords'] = combined.str.contains('|'.join(feature_keywords), regex=True).astype(int)
        
        # Check if text contains any question keywords
        features['has_question_keywords'] = combined.str.contains('|'.join(question_keywords), regex=True).astype(int)
        
        return features
    
    def get_feature_names(self) -> List[str]:
        """
        Get the list of metadata feature names.
        
        Returns:
            List of feature names (strings)
        """
        # Return the stored feature names
        return self.feature_names
