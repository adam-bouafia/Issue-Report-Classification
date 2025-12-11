"""Data persistence strategies."""

from abc import ABC, abstractmethod
import pandas as pd
import pickle
import json
from pathlib import Path
from typing import Any, Dict


class StorageBackend(ABC):
    """Abstract storage interface."""
    
    @abstractmethod
    def save_dataframe(self, df: pd.DataFrame, name: str) -> None:
        """Save dataframe."""
        pass
    
    @abstractmethod
    def load_dataframe(self, name: str) -> pd.DataFrame:
        """Load dataframe."""
        pass
    
    @abstractmethod
    def save_model(self, model: Any, name: str) -> None:
        """Save model."""
        pass
    
    @abstractmethod
    def load_model(self, name: str) -> Any:
        """Load model."""
        pass
    
    @abstractmethod
    def save_json(self, data: Dict, name: str) -> None:
        """Save JSON data."""
        pass


class FileStorage(StorageBackend):
    """File-based storage."""
    
    def __init__(self, base_dir: str) -> None:
        """Initialize storage."""
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
    
    def save(self, data: Any, filename: str, format_type: str = 'csv') -> None:
        """Save data to file."""
        if format_type == 'csv':
            path = self.base_dir / filename
            data.to_csv(path, index=False)
        elif format_type == 'pickle':
            path = self.base_dir / filename
            with open(path, 'wb') as f:
                pickle.dump(data, f)
        elif format_type == 'json':
            path = self.base_dir / filename
            with open(path, 'w') as f:
                json.dump(data, f, indent=2)
    
    def load(self, filename: str, format_type: str = 'csv') -> Any:
        """Load data from file."""
        if format_type == 'csv':
            path = self.base_dir / filename
            return pd.read_csv(path)
        elif format_type == 'pickle':
            path = self.base_dir / filename
            with open(path, 'rb') as f:
                return pickle.load(f)
        elif format_type == 'json':
            path = self.base_dir / filename
            with open(path, 'r') as f:
                return json.load(f)
    
    def save_dataframe(self, df: pd.DataFrame, name: str) -> None:
        """Save dataframe to CSV."""
        path = self.base_dir / f"{name}.csv"
        df.to_csv(path, index=False)
    
    def load_dataframe(self, name: str) -> pd.DataFrame:
        """Load dataframe from CSV."""
        path = self.base_dir / f"{name}.csv"
        return pd.read_csv(path)
    
    def save_model(self, model: Any, name: str) -> None:
        """Save model with pickle."""
        path = self.base_dir / f"{name}.pkl"
        with open(path, 'wb') as f:
            pickle.dump(model, f)
    
    def load_model(self, name: str) -> Any:
        """Load model from pickle."""
        path = self.base_dir / f"{name}.pkl"
        with open(path, 'rb') as f:
            return pickle.load(f)
    
    def save_json(self, data: Dict, name: str) -> None:
        """Save data to JSON."""
        path = self.base_dir / f"{name}.json"
        with open(path, 'w') as f:
            json.dump(data, f, indent=2)


class MemoryStorage(StorageBackend):
    """In-memory storage."""
    
    def __init__(self) -> None:
        """Initialize storage."""
        self._storage: dict[str, Any] = {}
        self._dataframes: dict[str, pd.DataFrame] = {}
        self._models: dict[str, Any] = {}
        self._json_data: dict[str, Dict] = {}
    
    def save(self, data: Any, key: str) -> None:
        """Save data in memory."""
        self._storage[key] = data
    
    def load(self, key: str) -> Any:
        """Load data from memory."""
        return self._storage.get(key)
    
    def save_dataframe(self, df: pd.DataFrame, name: str) -> None:
        """Save dataframe in memory."""
        self._dataframes[name] = df.copy()
    
    def load_dataframe(self, name: str) -> pd.DataFrame:
        """Load dataframe from memory."""
        return self._dataframes[name].copy()
    
    def save_model(self, model: Any, name: str) -> None:
        """Save model in memory."""
        self._models[name] = model
    
    def load_model(self, name: str) -> Any:
        """Load model from memory."""
        return self._models[name]
    
    def save_json(self, data: Dict, name: str) -> None:
        """Save JSON in memory."""
        self._json_data[name] = data
