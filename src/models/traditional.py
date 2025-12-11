"""
Traditional Machine Learning Classifiers for Multi-Label Classification.

This module provides sklearn-based classifiers wrapped for multi-label classification.
Supports Naive Bayes and Random Forest algorithms.
"""

import numpy as np
from numpy.typing import NDArray
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.multioutput import MultiOutputClassifier
from typing import Any

from .base import BaseClassifier


class TraditionalClassifier(BaseClassifier):
    """
    Wrapper for sklearn classifiers with multi-label support.
    
    This class wraps traditional machine learning algorithms for multi-label
    classification where each sample can have multiple labels (in our case,
    exactly 2: one repository and one issue type).
    
    Attributes:
        algorithm: The type of algorithm ('naive_bayes' or 'random_forest')
        model: MultiOutputClassifier wrapping the base sklearn model
    """
    
    def __init__(self, algorithm: str = 'naive_bayes', **kwargs: Any) -> None:
        """
        Initialize classifier for multi-label classification.
        
        Args:
            algorithm: Algorithm type - 'naive_bayes' or 'random_forest'
            **kwargs: Additional parameters passed to the base sklearn model
        
        Raises:
            KeyError: If algorithm is not supported
        """
        # Store the algorithm type for reference
        self.algorithm = algorithm
        
        # Create the base sklearn model
        base_model = self._create_base_model(**kwargs)
        
        # Wrap in MultiOutputClassifier for multi-label support
        # This trains one classifier per label (8 total in our case)
        self.model = MultiOutputClassifier(base_model)
    
    def _create_base_model(self, **kwargs: Any) -> Any:
        """
        Create base sklearn model based on algorithm type.
        
        Args:
            **kwargs: Additional parameters for the model
        
        Returns:
            Initialized sklearn classifier
        
        Raises:
            KeyError: If algorithm is not in the models dictionary
        """
        # Dictionary mapping algorithm names to sklearn classifiers
        models = {
            # Multinomial Naive Bayes - works well with TF-IDF features
            # Assumes features are frequency counts (non-negative)
            'naive_bayes': MultinomialNB(**kwargs),
            
            # Random Forest - ensemble of decision trees
            # Parameters:
            #   n_estimators=100: Use 100 trees in the forest
            #   random_state=42: For reproducibility
            #   n_jobs=-1: Use all CPU cores for parallel training
            'random_forest': RandomForestClassifier(
                n_estimators=100,
                random_state=42,
                n_jobs=-1,
                **kwargs
            )
        }
        
        # Return the requested model
        return models[self.algorithm]
    
    def fit(self, X: NDArray[np.float64], y: NDArray[np.int32]) -> 'TraditionalClassifier':
        """
        Train the multi-label classifier on the provided data.
        
        Args:
            X: Feature matrix of shape (n_samples, n_features)
               Contains TF-IDF or other numerical features
            y: Label matrix of shape (n_samples, n_labels) with binary values
               Binary matrix where 1 indicates the label is present
        
        Returns:
            self: The trained classifier instance for method chaining
        """
        # Train the MultiOutputClassifier
        # This internally trains one classifier per label (8 total)
        self.model.fit(X, y)
        
        # Return self to allow chaining: model.fit(X, y).predict(X_test)
        return self
    
    def predict(self, X: NDArray[np.float64]) -> NDArray[np.int32]:
        """
        Make predictions for new samples.
        
        Args:
            X: Feature matrix of shape (n_samples, n_features)
            
        Returns:
            Binary predictions of shape (n_samples, n_labels)
            Binary matrix where 1 indicates predicted label presence
        """
        # Predict using all internal classifiers
        # Each classifier predicts one label independently
        # Convert to int32 to match expected type
        return self.model.predict(X).astype(np.int32)
    
    def predict_proba(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        """
        Get prediction probabilities for each label.
        
        Returns probability scores that can be used for ranking predictions
        or setting custom thresholds.
        
        Args:
            X: Feature matrix of shape (n_samples, n_features)
        
        Returns:
            Probability matrix of shape (n_samples, n_labels)
            Each value is the probability (0.0-1.0) that the sample
            has that particular label
        
        Raises:
            NotImplementedError: If the algorithm doesn't support probabilities
        """
        # Check if the underlying model supports probability predictions
        if hasattr(self.model, 'predict_proba'):
            # Get probabilities for each label
            # Returns a list of (n_samples, 2) arrays, one per label
            probas = self.model.predict_proba(X)
            
            # Extract probability of positive class (label present) for each label
            # Each proba array has shape (n_samples, 2):
            #   - Column 0: probability label is absent (class 0)
            #   - Column 1: probability label is present (class 1)
            # We stack the positive class probabilities (index 1) into a matrix
            return np.column_stack([proba[:, 1] for proba in probas])
        
        # If model doesn't support probabilities, raise an error
        raise NotImplementedError(f"{self.algorithm} doesn't support probabilities")
