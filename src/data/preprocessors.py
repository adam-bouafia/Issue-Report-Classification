"""
Text Preprocessing and Cleaning for Issue Classification.

This module provides utilities for cleaning raw issue text and encoding
multi-label classifications into binary vectors.
"""

import re
import numpy as np
import pandas as pd
from numpy.typing import NDArray


class TextCleaner:
    """
    Clean and normalize text data from GitHub issues.
    
    Removes URLs, extra whitespace, and normalizes text format
    for feature extraction.
    """
    
    def clean(self, text: str) -> str:
        """
        Clean a single text string.
        
        Args:
            text: Raw text string (may be NaN/None)
        
        Returns:
            Cleaned text string (empty string if input was NaN)
        """
        # Handle missing values
        if pd.isna(text):
            return ''
        
        # Remove URLs (http:// or https://)
        # Pattern matches: https?:// followed by non-whitespace
        text = re.sub(r'https?://\S+', ' ', text)
        
        # Normalize whitespace (replace multiple spaces/tabs/newlines with single space)
        text = re.sub(r'\s+', ' ', text)
        
        # Remove leading/trailing whitespace
        return text.strip()
    
    @staticmethod
    def clean_text(text: str) -> str:
        """
        Clean a single text string (static method version).
        
        This is a static version for convenience when you don't need
        an instance of TextCleaner.
        
        Args:
            text: Raw text string (may be NaN/None)
        
        Returns:
            Cleaned text string (empty string if input was NaN)
        """
        # Handle missing values
        if pd.isna(text):
            return ''
        
        # Remove URLs (http:// or https://)
        text = re.sub(r'https?://\S+', ' ', text)
        
        # Normalize whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove leading/trailing whitespace
        return text.strip()
    
    def clean_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean all text columns in a DataFrame.
        
        Applies cleaning to both 'title' and 'body' columns.
        
        Args:
            df: DataFrame with 'title' and 'body' columns
        
        Returns:
            New DataFrame with cleaned text columns
        """
        # Create a copy to avoid modifying the original
        df = df.copy()
        
        # Clean the title column
        df['title'] = df['title'].apply(self.clean)
        
        # Clean the body column
        df['body'] = df['body'].apply(self.clean)
        
        return df


class MultiLabelEncoder:
    """
    Encode repository and issue label pairs into binary vectors.
    
    Converts our multi-label problem into a binary matrix where:
    - 8 total labels: 5 repositories + 3 issue types
    - Each sample has exactly 2 ones: 1 repository + 1 issue type
    
    Example:
        Input: repo='facebook/react', label='bug'
        Output: [1, 0, 0, 0, 0, 1, 0, 0]
                 ^                 ^
                 react             bug
    """
    
    def __init__(self) -> None:
        """
        Initialize the encoder with predefined label mappings.
        
        Sets up the label-to-index mapping for all 8 categories.
        """
        # Import the list of all 8 labels
        from ..core.types import ALL_LABELS
        
        # Store the label list
        self.all_labels = ALL_LABELS
        
        # Store the number of labels (8)
        self.n_labels = len(ALL_LABELS)
        
        # Create mapping from label string to position index
        # Example: {'facebook/react': 0, 'tensorflow/tensorflow': 1, ...}
        self._label_to_idx = {label: idx for idx, label in enumerate(ALL_LABELS)}
    
    def transform(self, df: pd.DataFrame) -> NDArray[np.int32]:
        """
        Transform repository and label columns into binary matrix.
        
        Args:
            df: DataFrame with 'repo' and 'label' columns
                Example row: {'repo': 'facebook/react', 'label': 'bug'}
            
        Returns:
            Binary matrix of shape (n_samples, 8)
            Each row has exactly 2 ones (1 for repo, 1 for issue type)
        """
        # Get number of samples
        n_samples = len(df)
        
        # Initialize zero matrix
        # Shape: (number of samples, 8 labels)
        y = np.zeros((n_samples, self.n_labels), dtype=np.int32)
        
        # Iterate through each sample
        for i, (_, row) in enumerate(df.iterrows()):
            # Extract repository name (e.g., 'facebook/react')
            repo = row['repo']
            
            # Extract issue label (e.g., 'bug')
            label = row['label']
            
            # Set repository bit to 1 if it exists in our label mapping
            if repo in self._label_to_idx:
                # Get the index for this repository (0-4)
                y[i, self._label_to_idx[repo]] = 1
            
            # Set issue type bit to 1 if it exists in our label mapping
            if label in self._label_to_idx:
                # Get the index for this issue type (5-7)
                y[i, self._label_to_idx[label]] = 1
        
        return y
    
    def inverse_transform(self, y: NDArray[np.int32]) -> list[list[str]]:
        """
        Convert binary matrix back to human-readable label lists.
        
        This is useful for interpreting predictions.
        
        Args:
            y: Binary matrix of shape (n_samples, 8)
        
        Returns:
            List of label lists for each sample
            Example: [['facebook/react', 'bug'], ['tensorflow/tensorflow', 'feature']]
        """
        # Initialize result list
        result = []
        
        # Process each row (each sample)
        for row in y:
            # Find indices where value is 1
            # Convert each index back to its label string
            labels = [self.all_labels[idx] for idx, val in enumerate(row) if val == 1]
            
            # Add this sample's labels to result
            result.append(labels)
        
        return result
