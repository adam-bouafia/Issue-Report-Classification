"""Pipeline orchestrator."""

import pandas as pd
import numpy as np
from numpy.typing import NDArray
from typing import Dict, List, Tuple, Any

from src.core.config import FeatureConfig, ModelConfig, PathConfig
from src.core.types import AlgorithmType, ALL_LABELS
from src.data.loaders import DataLoader
from src.data.preprocessors import TextCleaner, MultiLabelEncoder
from src.features.tfidf_features import TfidfFeatureExtractor
from src.features.metadata_features import MetadataFeatureExtractor
from src.models.traditional import TraditionalClassifier
from src.models.deep_learning import SentenceTransformerClassifier
from src.evaluation.metrics import MetricsCalculator


class IssueClassificationPipeline:
    """Main pipeline orchestrating the full classification workflow."""
    
    def __init__(
        self,
        feature_config: FeatureConfig,
        model_config: ModelConfig,
        path_config: PathConfig
    ) -> None:
        """Initialize pipeline."""
        self.feature_config = feature_config
        self.model_config = model_config
        self.path_config = path_config
        
        self.data_loader = DataLoader(
            train_path=path_config.train_data,
            test_path=path_config.test_data
        )
        self.text_cleaner = TextCleaner()
        self.multilabel_encoder = MultiLabelEncoder()
        self.tfidf_extractor = TfidfFeatureExtractor(
            max_features=feature_config.max_tfidf_features,
            ngram_range=feature_config.ngram_range
        )
        self.metadata_extractor = MetadataFeatureExtractor()
        self.metrics_calculator = MetricsCalculator()
        
        self.train_df: pd.DataFrame = None
        self.test_df: pd.DataFrame = None
        self.X_train: NDArray[np.float64] = None
        self.X_test: NDArray[np.float64] = None
        self.y_train: NDArray[np.int32] = None
        self.y_test: NDArray[np.int32] = None
    
    def load_data(self) -> None:
        """Load train and test data."""
        self.train_df, self.test_df = self.data_loader.load_both()
    
    def preprocess_data(self) -> None:
        """Clean text and encode labels for multi-label classification."""
        self.train_df['cleaned_title'] = self.train_df['title'].apply(
            self.text_cleaner.clean
        )
        self.train_df['cleaned_body'] = self.train_df['body'].apply(
            self.text_cleaner.clean
        )
        self.test_df['cleaned_title'] = self.test_df['title'].apply(
            self.text_cleaner.clean
        )
        self.test_df['cleaned_body'] = self.test_df['body'].apply(
            self.text_cleaner.clean
        )
        
        self.y_train = self.multilabel_encoder.transform(self.train_df)
        self.y_test = self.multilabel_encoder.transform(self.test_df)
    
    def extract_features(self) -> None:
        """Extract TF-IDF and metadata features."""
        train_text = (
            self.train_df['cleaned_title'] + ' ' + 
            self.train_df['cleaned_body']
        ).values
        test_text = (
            self.test_df['cleaned_title'] + ' ' +
            self.test_df['cleaned_body']
        ).values
        
        tfidf_train = self.tfidf_extractor.fit_transform(train_text)
        tfidf_test = self.tfidf_extractor.transform(test_text)
        
        meta_train = self.metadata_extractor.fit_transform(
            self.train_df['title'].values,
            self.train_df['body'].values
        )
        meta_test = self.metadata_extractor.transform(
            self.test_df['title'].values,
            self.test_df['body'].values
        )
        
        self.X_train = np.hstack([tfidf_train, meta_train])
        self.X_test = np.hstack([tfidf_test, meta_test])
    
    def train_traditional_model(
        self,
        algorithm: AlgorithmType
    ) -> TraditionalClassifier:
        """Train a traditional classifier."""
        model = TraditionalClassifier(
            algorithm=algorithm,
            random_state=self.model_config.random_state
        )
        model.fit(self.X_train, self.y_train)
        return model
    
    def train_deep_model(self) -> SentenceTransformerClassifier:
        """Train sentence transformer model."""
        train_text = (
            self.train_df['title'] + ' ' + self.train_df['body']
        ).tolist()
        model = SentenceTransformerClassifier()
        model.fit(train_text, self.y_train)
        return model
    
    def evaluate_model(
        self,
        model: Any,
        use_deep_learning: bool = False
    ) -> Dict[str, Any]:
        """Test model on test set using multi-label metrics."""
        if use_deep_learning:
            test_text = (
                self.test_df['title'] + ' ' + self.test_df['body']
            ).tolist()
            y_pred = model.predict(test_text)
        else:
            y_pred = model.predict(self.X_test)
        
        metrics = self.metrics_calculator.calculate_multilabel(
            y_true=self.y_test,
            y_pred=y_pred,
            label_names=ALL_LABELS
        )
        return metrics
    
    def run_full_pipeline(self) -> Dict[str, Dict[str, Any]]:
        """Run complete pipeline for all models."""
        self.load_data()
        self.preprocess_data()
        self.extract_features()
        
        results = {}
        
        traditional_algorithms = [
            AlgorithmType.NAIVE_BAYES,
            AlgorithmType.LOGISTIC,
            AlgorithmType.RANDOM_FOREST
        ]
        
        for algo in traditional_algorithms:
            model = self.train_traditional_model(algo)
            metrics = self.evaluate_model(model, use_deep_learning=False)
            results[algo.value] = metrics
        
        deep_model = self.train_deep_model()
        deep_metrics = self.evaluate_model(deep_model, use_deep_learning=True)
        results['sentence_transformer'] = deep_metrics
        
        return results
