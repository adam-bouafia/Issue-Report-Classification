"""Plotting and visualization utilities."""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from numpy.typing import NDArray
from pathlib import Path
from typing import List, Optional


class ResultsPlotter:
    """Generate plots and visualizations."""
    
    def __init__(self, output_dir: str = 'output') -> None:
        """Initialize plotter."""
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        sns.set_style('whitegrid')
        plt.rcParams['figure.figsize'] = (10, 6)
    
    def plot_confusion_matrix(
        self,
        cm: NDArray[np.int32],
        class_names: List[str],
        title: str,
        filename: Optional[str] = None
    ) -> None:
        """Plot confusion matrix."""
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=class_names, yticklabels=class_names)
        plt.title(title)
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        
        if filename:
            filepath = self.output_dir / filename
            plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.show()
