"""Export results to files."""

import json
import pandas as pd
from pathlib import Path
from typing import Any, Dict


class ResultsExporter:
    """Export results to various formats."""
    
    def __init__(self, output_dir: str = 'output') -> None:
        """Initialize exporter."""
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def export_metrics(self, metrics: Dict[str, Any], filename: str) -> None:
        """Export metrics to JSON."""
        filepath = self.output_dir / filename
        with open(filepath, 'w') as f:
            json.dump(metrics, f, indent=2, default=str)
    
    def export_dataframe(self, df: pd.DataFrame, filename: str) -> None:
        """Export DataFrame to CSV."""
        filepath = self.output_dir / filename
        df.to_csv(filepath, index=False)
