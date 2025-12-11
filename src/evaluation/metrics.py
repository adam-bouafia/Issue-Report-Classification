"""
Evaluation Metrics for Multi-Label Classification.

This module calculates comprehensive metrics for evaluating multi-label
classification performance, including subset accuracy, hamming loss,
and per-label precision/recall/F1.
"""

from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    confusion_matrix, matthews_corrcoef,
    hamming_loss, jaccard_score, multilabel_confusion_matrix
)
import numpy as np
from numpy.typing import NDArray
from typing import Dict, List, Optional


class MetricsCalculator:
    """
    Calculate comprehensive metrics for multi-label classification.
    
    Provides both aggregate metrics (subset accuracy, hamming loss) and
    per-label metrics (precision, recall, F1) with multiple averaging strategies.
    """
    
    @staticmethod
    def calculate_multilabel(
        y_true: NDArray[np.int32],
        y_pred: NDArray[np.int32],
        label_names: Optional[List[str]] = None
    ) -> Dict[str, float | list]:
        """
        Calculate comprehensive multi-label classification metrics.
        
        Args:
            y_true: True labels of shape (n_samples, n_labels)
                   Binary matrix where 1 indicates label presence
            y_pred: Predicted labels of shape (n_samples, n_labels)
                   Binary matrix where 1 indicates predicted label presence
            label_names: Optional names of all 8 labels for detailed reporting
            
        Returns:
            Dictionary containing:
            - subset_accuracy: Fraction of samples with all labels correct
            - hamming_loss: Fraction of incorrect label predictions
            - jaccard scores: Intersection over union (micro & macro)
            - precision/recall/F1: Multiple averaging strategies
            - per-label metrics: Individual performance for each of 8 labels
        """
        # Subset Accuracy (most strict metric)
        # Measures fraction of samples where ALL labels are predicted correctly
        # For our problem: both repository AND issue type must be correct
        subset_acc = accuracy_score(y_true, y_pred)
        
        # Hamming Loss (label-wise error rate)
        # Measures fraction of labels that are incorrectly predicted
        # Range: 0 (perfect) to 1 (all wrong)
        # Formula: (# wrong labels) / (total # labels)
        hamming = hamming_loss(y_true, y_pred)
        
        # Jaccard Score (intersection over union)
        # Micro: Treats all label predictions equally
        # Macro: Averages per-label scores (gives equal weight to each label)
        jaccard_micro = jaccard_score(y_true, y_pred, average='micro', zero_division=0)
        jaccard_macro = jaccard_score(y_true, y_pred, average='macro', zero_division=0)
        
        # Precision, Recall, F1 with Micro Averaging
        # Micro: Aggregate counts across all labels, then compute metrics
        # Treats each label prediction equally (good for imbalanced datasets)
        precision_micro, recall_micro, f1_micro, _ = precision_recall_fscore_support(
            y_true, y_pred, average='micro', zero_division=0
        )
        
        # Precision, Recall, F1 with Macro Averaging
        # Macro: Compute metrics per label, then average
        # Gives equal importance to each label (good for balanced evaluation)
        precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
            y_true, y_pred, average='macro', zero_division=0
        )
        
        # Precision, Recall, F1 with Weighted Averaging
        # Weighted: Compute metrics per label, then average weighted by support
        # Accounts for label frequency (more common labels have more weight)
        precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(
            y_true, y_pred, average='weighted', zero_division=0
        )
        
        # Per-Label Metrics (no averaging)
        # Returns individual precision/recall/F1 for each of 8 labels
        # Useful for identifying which labels are harder to predict
        precision_per_label, recall_per_label, f1_per_label, support = precision_recall_fscore_support(
            y_true, y_pred, average=None, zero_division=0
        )
        
        # Multi-Label Confusion Matrix
        # Returns one 2x2 confusion matrix per label
        # Each matrix shows: [[TN, FP], [FN, TP]]
        mcm = multilabel_confusion_matrix(y_true, y_pred)
        
        # Build results dictionary
        results: Dict[str, float | list] = {
            # Overall metrics (most important for multi-label)
            'subset_accuracy': float(subset_acc),  # Primary metric: exact match
            'hamming_loss': float(hamming),        # Label-wise error rate
            'jaccard_micro': float(jaccard_micro), # IoU micro-averaged
            'jaccard_macro': float(jaccard_macro), # IoU macro-averaged
            
            # Micro-averaged metrics (aggregate across all labels)
            'precision_micro': float(precision_micro),
            'recall_micro': float(recall_micro),
            'f1_micro': float(f1_micro),
            
            # Macro-averaged metrics (average of per-label metrics)
            'precision_macro': float(precision_macro),
            'recall_macro': float(recall_macro),
            'f1_macro': float(f1_macro),
            
            # Weighted-averaged metrics (weighted by support)
            'precision_weighted': float(precision_weighted),
            'recall_weighted': float(recall_weighted),
            'f1_weighted': float(f1_weighted),
            
            # Per-label metrics (arrays of length 8)
            'precision_per_label': precision_per_label.tolist(),
            'recall_per_label': recall_per_label.tolist(),
            'f1_per_label': f1_per_label.tolist(),
            'support_per_label': support.tolist(),  # Number of true instances per label
            
            # Confusion matrices (one 2x2 matrix per label)
            'multilabel_confusion_matrix': mcm.tolist()
        }
        
        # Add human-readable named metrics if label names provided
        # Creates entries like 'precision_facebook/react', 'f1_bug', etc.
        if label_names:
            for i, name in enumerate(label_names):
                # Precision for this specific label
                results[f'precision_{name}'] = float(precision_per_label[i])
                
                # Recall for this specific label
                results[f'recall_{name}'] = float(recall_per_label[i])
                
                # F1 for this specific label
                results[f'f1_{name}'] = float(f1_per_label[i])
                
                # Support: number of true instances of this label in dataset
                results[f'support_{name}'] = int(support[i])
        
        return results
