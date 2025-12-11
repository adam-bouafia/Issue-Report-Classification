"""
TF-IDF Feature Extraction for Text Classification.

This module extracts Term Frequency-Inverse Document Frequency (TF-IDF)
features from issue text for traditional machine learning classifiers.
"""

import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from typing import List, Tuple

from .extractors import FeatureExtractor


class TfidfFeatureExtractor(FeatureExtractor):
    """
    Extract TF-IDF features from issue text.
    
    TF-IDF (Term Frequency-Inverse Document Frequency) converts text
    into numerical vectors where each dimension represents a word/n-gram
    and the value indicates its importance in the document.
    """
    
    def __init__(self, max_features: int = 5000, ngram_range: Tuple[int, int] = (1, 3)) -> None:
        """
        Initialize the TF-IDF vectorizer with parameters.
        
        Args:
            max_features: Maximum number of features to extract (default: 5000)
                         Only keeps the top 5000 most important terms
            ngram_range: Range of n-grams to extract (default: (1, 3))
                        (1, 3) means: unigrams, bigrams, and trigrams
                        Example: "fix the bug" → ["fix", "bug", "fix bug", "fix the bug"]
                        (common words like "the" are filtered by stop_words)
        """
        # Create sklearn's TfidfVectorizer
        self.vectorizer = TfidfVectorizer(
            # Keep only top 5000 features ranked by term frequency across corpus
            max_features=max_features,
            
            # Extract 1-grams, 2-grams, and 3-grams
            # This captures both individual words and common phrases
            ngram_range=ngram_range,
            
            # Remove common English words (the, is, at, etc.)
            # These don't carry much meaning for classification
            stop_words='english'
        )
    
    def fit(self, df: pd.DataFrame) -> 'TfidfFeatureExtractor':
        """
        Learn the vocabulary from training data.
        
        Builds the dictionary of terms and calculates their IDF
        (Inverse Document Frequency) values.
        
        Args:
            df: DataFrame with 'title' and 'body' columns
        
        Returns:
            self: The fitted extractor instance for method chaining
        """
        # Combine title and body into single text field
        # fillna('') handles missing values by replacing with empty string
        text = df['title'].fillna('') + ' ' + df['body'].fillna('')
        
        # Fit the vectorizer on the combined text
        # This learns which words/n-grams are important across the dataset
        self.vectorizer.fit(text)
        
        # Return self to allow chaining: extractor.fit(train_df).transform(test_df)
        return self
    
    def transform(self, df: pd.DataFrame) -> csr_matrix:
        """
        Convert issue text to TF-IDF feature vectors.
        
        Uses the vocabulary learned during fit() to transform texts.
        
        Args:
            df: DataFrame with 'title' and 'body' columns
        
        Returns:
            Sparse matrix of shape (n_samples, max_features)
            Each row is a TF-IDF vector for one issue
            Returned as sparse matrix for memory efficiency
        """
        # Combine title and body into single text field
        text = df['title'].fillna('') + ' ' + df['body'].fillna('')
        
        # Transform text to TF-IDF sparse matrix
        # Sparse format saves memory (most values are 0)
        return self.vectorizer.transform(text)
    
    def get_feature_names(self) -> List[str]:
        """
        Get the list of feature names (words/n-grams) in the vocabulary.
        
        Useful for understanding which terms the model considers important.
        
        Returns:
            List of feature names (strings)
            Length is max_features or less
        """
        # Get feature names from the fitted vectorizer
        # Returns numpy array, convert to Python list
        return self.vectorizer.get_feature_names_out().tolist()
