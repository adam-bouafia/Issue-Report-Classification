"""
Type Definitions and Enumerations for Issue Classification.

This module defines the data types, enums, and protocols used throughout
the issue classification system.
"""

from enum import Enum
from typing import Protocol
import numpy as np
from numpy.typing import NDArray


class LabelType(Enum):
    """
    Issue label types for categorization.
    
    Represents the three types of issues we classify in the dataset.
    """
    # Bug reports - errors, crashes, unexpected behavior
    BUG = 'bug'
    
    # Feature requests - new functionality, enhancements
    FEATURE = 'feature'
    
    # Questions - user inquiries, how-to questions
    QUESTION = 'question'


class RepositoryType(Enum):
    """
    Repository types for multi-label classification.
    
    Represents the five GitHub repositories in our dataset.
    """
    # React - JavaScript library for building UIs
    FACEBOOK_REACT = 'facebook/react'
    
    # TensorFlow - machine learning framework
    TENSORFLOW = 'tensorflow/tensorflow'
    
    # VS Code - code editor
    VSCODE = 'microsoft/vscode'
    
    # Bitcoin - cryptocurrency software
    BITCOIN = 'bitcoin/bitcoin'
    
    # OpenCV - computer vision library
    OPENCV = 'opencv/opencv'


# Multi-label classification: 8 total categories
# Each issue must be assigned exactly 2 labels:
#   1. One repository (from 5 options)
#   2. One issue type (from 3 options)
ALL_LABELS = [
    # Repository labels (first 5 positions in label vector)
    'facebook/react',
    'tensorflow/tensorflow',
    'microsoft/vscode',
    'bitcoin/bitcoin',
    'opencv/opencv',
    
    # Issue type labels (last 3 positions in label vector)
    'bug',
    'feature',
    'question'
]


class AlgorithmType(Enum):
    """
    Machine learning algorithms supported in this project.
    
    These are the three algorithms used in the final experiments.
    """
    # Multinomial Naive Bayes - probabilistic classifier
    NAIVE_BAYES = 'naive_bayes'
    
    # Random Forest - ensemble of decision trees
    RANDOM_FOREST = 'random_forest'
    
    # Sentence Transformer - deep learning with semantic embeddings
    SENTENCE_TRANSFORMER = 'sentence_transformer'


class Classifier(Protocol):
    """
    Protocol defining the interface for all classifiers.
    
    All classifier implementations must provide fit() and predict() methods
    with these exact signatures. This allows polymorphic usage of different
    algorithms.
    """
    
    def fit(self, X: NDArray[np.float64], y: NDArray[np.int32]) -> 'Classifier':
        """
        Train the classifier on labeled data.
        
        Args:
            X: Feature matrix of shape (n_samples, n_features)
            y: Label matrix of shape (n_samples, n_labels) with binary values
               For multi-label classification, each row has multiple 1s
        
        Returns:
            The trained classifier instance (for method chaining)
        """
        ...
    
    def predict(self, X: NDArray[np.float64]) -> NDArray[np.int32]:
        """
        Make predictions for new samples.
        
        Args:
            X: Feature matrix of shape (n_samples, n_features)
        
        Returns:
            Predictions of shape (n_samples, n_labels) with binary values
            For multi-label classification, each row has multiple 1s
        """
        ...
