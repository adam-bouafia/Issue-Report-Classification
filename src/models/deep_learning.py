"""
Deep Learning Models using Sentence Transformers.

This module implements a two-stage classifier:
1. Sentence Transformer encodes text into dense semantic embeddings
2. Logistic Regression classifies the embeddings for multi-label prediction

Note: The Logistic Regression here is used on dense embeddings (384-dim vectors),
not on sparse TF-IDF features. This approach works well because embeddings capture
semantic meaning in a continuous space.
"""

import numpy as np
from numpy.typing import NDArray
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.multioutput import MultiOutputClassifier
from typing import List

from .base import BaseClassifier


class SentenceTransformerClassifier(BaseClassifier):
    """
    Sentence Transformer with Logistic Regression for multi-label classification.
    
    Architecture:
        1. Sentence Transformer (all-MiniLM-L6-v2): Converts text → 384-dim embeddings
        2. Logistic Regression layer: Learns to classify embeddings → 8 binary labels
    
    This approach captures semantic meaning better than TF-IDF bag-of-words,
    achieving the best performance in our experiments (91.32% subset accuracy).
    """
    
    def __init__(self, model_name: str = 'all-MiniLM-L6-v2') -> None:
        """
        Initialize the two-stage classification model.
        
        Args:
            model_name: Hugging Face model name for sentence embeddings
                       Default: 'all-MiniLM-L6-v2' (384-dim, fast, good quality)
        """
        # Initialize pre-trained Sentence Transformer
        # This is a neural network that converts text to dense vectors
        # all-MiniLM-L6-v2 produces 384-dimensional embeddings
        self.encoder = SentenceTransformer(model_name)
        
        # Create Logistic Regression classifier for the embeddings
        # max_iter=1000: Maximum iterations for optimization convergence
        base_clf = LogisticRegression(max_iter=1000)
        
        # Wrap in MultiOutputClassifier for multi-label support
        # This trains one LR classifier per label (8 total)
        # Note: This LR usage is different from sparse TF-IDF features
        # Here we classify dense semantic embeddings, which works very well
        self.classifier = MultiOutputClassifier(base_clf)
    
    def fit(self, texts: List[str], y: NDArray[np.int32]) -> 'SentenceTransformerClassifier':
        """
        Train the model on raw text data.
        
        Args:
            texts: List of text strings (issue title + body)
            y: Label matrix of shape (n_samples, n_labels) with binary values
               Each row has 2 ones (1 repository + 1 issue type)
        
        Returns:
            self: The trained classifier instance for method chaining
        """
        # Encode all texts into embeddings
        # Shape: (n_samples, 384) - each text becomes a 384-dim vector
        # show_progress_bar=True displays progress during encoding
        embeddings = self.encoder.encode(texts, show_progress_bar=True)
        
        # Train the Logistic Regression classifiers on the embeddings
        # Each of 8 classifiers learns to predict one label from the 384-dim vector
        self.classifier.fit(embeddings, y)
        
        # Return self to allow chaining
        return self
    
    def predict(self, texts: List[str]) -> NDArray[np.int32]:
        """
        Make predictions for new text samples.
        
        Args:
            texts: List of text strings to classify
            
        Returns:
            Binary predictions of shape (n_samples, n_labels)
            Each row has the predicted labels (typically 2 ones)
        """
        # Encode texts to embeddings
        # Shape: (n_samples, 384)
        embeddings = self.encoder.encode(texts, show_progress_bar=True)
        
        # Predict labels from embeddings
        # Shape: (n_samples, 8)
        return self.classifier.predict(embeddings)
    
    def predict_proba(self, texts: List[str]) -> NDArray[np.float64]:
        """
        Get prediction probabilities for each label.
        
        Args:
            texts: List of text strings to classify
            
        Returns:
            Probability matrix of shape (n_samples, n_labels)
            Each value is the probability (0.0-1.0) of label presence
        """
        # Encode texts to embeddings
        # Shape: (n_samples, 384)
        embeddings = self.encoder.encode(texts, show_progress_bar=True)
        
        # Get probabilities for each label
        # Returns list of (n_samples, 2) arrays, one per label
        probas = self.classifier.predict_proba(embeddings)
        
        # Extract probability of positive class (label present) for each label
        # Each proba array has shape (n_samples, 2):
        #   - Column 0: probability label is absent
        #   - Column 1: probability label is present
        # We stack the positive class probabilities (index 1) into a matrix
        return np.column_stack([proba[:, 1] for proba in probas])
