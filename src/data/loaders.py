"""
Data Loading Utilities for Issue Classification.

This module provides a simple class for loading training and test datasets
from CSV files.
"""

import pandas as pd
from pathlib import Path
from typing import Tuple


class DataLoader:
    """
    Load training and test datasets from CSV files.
    
    Handles file path management and CSV reading for both train and test data.
    """
    
    def __init__(self, train_path: str, test_path: str) -> None:
        """
        Initialize the data loader with file paths.
        
        Args:
            train_path: Path to training CSV file (issues_train.csv)
            test_path: Path to test CSV file (issues_test.csv)
        """
        # Convert string paths to Path objects for better path handling
        self.train_path = Path(train_path)
        self.test_path = Path(test_path)
    
    def load_train_data(self) -> pd.DataFrame:
        """
        Load the training dataset.
        
        Returns:
            DataFrame with columns: 'title', 'body', 'repo', 'label'
            Contains GitHub issues for model training
        """
        # Read training CSV file into DataFrame
        return pd.read_csv(self.train_path)
    
    def load_test_data(self) -> pd.DataFrame:
        """
        Load the test dataset.
        
        Returns:
            DataFrame with columns: 'title', 'body', 'repo', 'label'
            Contains GitHub issues for model evaluation
        """
        # Read test CSV file into DataFrame
        return pd.read_csv(self.test_path)
    
    def load_both(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Load both training and test datasets.
        
        Convenience method for loading both datasets at once.
        
        Returns:
            Tuple of (train_df, test_df)
            Both DataFrames have columns: 'title', 'body', 'repo', 'label'
        """
        # Load training data
        train_df = self.load_train_data()
        
        # Load test data
        test_df = self.load_test_data()
        
        # Return both as a tuple
        return train_df, test_df
