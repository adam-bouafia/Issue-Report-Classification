# Usage Examples

## Running the Pipeline

### Basic Usage

Run all traditional ML models with default settings:

```bash
python main.py
```

### Run Specific Algorithms

```bash
# Random Forest only
python main.py --algorithms random_forest

# Multiple specific algorithms
python main.py --algorithms random_forest svm logistic_regression
```

### With Deep Learning

```bash
python main.py --use-deep-learning
```

### With Cross-Validation

```bash
# 5-fold cross-validation
python main.py --cv-folds 5

# 10-fold with specific algorithms
python main.py --cv-folds 10 --algorithms random_forest svm
```

### Custom Configuration

```bash
python main.py \
  --max-features 10000 \
  --ngram-max 2 \
  --train-data data/raw/issues_train.csv \
  --test-data data/raw/issues_test.csv \
  --output-dir results \
  --random-state 42
```

## Using the Jupyter Notebook

```bash
jupyter lab notebooks/classification.ipynb
```

The notebook provides:
- Interactive data exploration
- Feature analysis
- Model training and evaluation
- Visualization generation

## Programmatic Usage

### Basic Pipeline

```python
from src.pipeline.orchestrator import IssueClassificationPipeline
from src.core.config import FeatureConfig, ModelConfig, PathConfig
from src.core.types import AlgorithmType

# Configure pipeline
feature_config = FeatureConfig(
    max_tfidf_features=5000,
    ngram_range=(1, 3),
    use_metadata=True
)

model_config = ModelConfig(
    random_state=42,
    cv_folds=5
)

path_config = PathConfig(
    train_data='data/raw/issues_train.csv',
    test_data='data/raw/issues_test.csv',
    output_dir='output'
)

# Initialize pipeline
pipeline = IssueClassificationPipeline(
    feature_config=feature_config,
    model_config=model_config,
    path_config=path_config
)

# Load and preprocess data
pipeline.load_data()
pipeline.preprocess_data()
pipeline.extract_features()

# Train a model
model = pipeline.train_traditional_model(AlgorithmType.RANDOM_FOREST)

# Evaluate
metrics = pipeline.evaluate_model(model, use_deep_learning=False)
print(metrics)
```

### Using Memory vs File Storage

The system supports flexible data persistence through the `StorageBackend` abstraction.

#### File-Based Storage

```python
from src.data.storage import FileStorage

# Initialize file storage
storage = FileStorage(base_dir='data/processed')

# Save dataframe
import pandas as pd
df = pd.DataFrame({'a': [1, 2, 3], 'b': [4, 5, 6]})
storage.save_dataframe(df, 'my_data')

# Load dataframe
loaded_df = storage.load_dataframe('my_data')

# Save model
from sklearn.ensemble import RandomForestClassifier
model = RandomForestClassifier()
storage.save_model(model, 'my_model')

# Load model
loaded_model = storage.load_model('my_model')

# Save metrics/results
metrics = {'accuracy': 0.95, 'f1': 0.92}
storage.save_json(metrics, 'results')
```

#### In-Memory Storage

```python
from src.data.storage import MemoryStorage

# Initialize memory storage
storage = MemoryStorage()

# Save dataframe in memory
import pandas as pd
df = pd.DataFrame({'a': [1, 2, 3], 'b': [4, 5, 6]})
storage.save_dataframe(df, 'my_data')

# Load dataframe from memory
loaded_df = storage.load_dataframe('my_data')

# Save model in memory
from sklearn.ensemble import RandomForestClassifier
model = RandomForestClassifier()
storage.save_model(model, 'my_model')

# Load model from memory
loaded_model = storage.load_model('my_model')

# Save results in memory
metrics = {'accuracy': 0.95, 'f1': 0.92}
storage.save_json(metrics, 'results')
```

#### Switching Between Storage Types

The beauty of the abstraction is that you can switch storage types with minimal code changes:

```python
from src.data.storage import FileStorage, MemoryStorage, StorageBackend

class DataManager:
    def __init__(self, storage: StorageBackend):
        self.storage = storage
    
    def save_results(self, df, model, metrics):
        self.storage.save_dataframe(df, 'results')
        self.storage.save_model(model, 'trained_model')
        self.storage.save_json(metrics, 'metrics')
    
    def load_results(self):
        df = self.storage.load_dataframe('results')
        model = self.storage.load_model('trained_model')
        return df, model

# Use file storage
manager = DataManager(FileStorage('output'))
manager.save_results(df, model, metrics)

# Switch to memory storage - same interface!
manager = DataManager(MemoryStorage())
manager.save_results(df, model, metrics)
```

### Individual Components

#### Data Loading

```python
from src.data.loaders import DataLoader

loader = DataLoader(
    train_path='data/raw/issues_train.csv',
    test_path='data/raw/issues_test.csv'
)

train_df = loader.load_train_data()
test_df = loader.load_test_data()
```

#### Text Preprocessing

```python
from src.data.preprocessors import TextCleaner, MultiLabelEncoder

# Clean text
cleaner = TextCleaner()
cleaned_text = cleaner.clean("Check out https://example.com for details!")
# Output: "check details"

# Encode labels
encoder = MultiLabelEncoder()
labels_encoded = encoder.transform(train_df)
```

#### Feature Extraction

```python
from src.features.tfidf_features import TfidfFeatureExtractor
from src.features.metadata_features import MetadataFeatureExtractor

# TF-IDF features
tfidf = TfidfFeatureExtractor(max_features=5000, ngram_range=(1, 3))
tfidf_features = tfidf.fit_transform(train_texts)

# Metadata features
metadata = MetadataFeatureExtractor()
meta_features = metadata.fit_transform(titles, bodies)

# Combine features
import numpy as np
combined = np.hstack([tfidf_features, meta_features])
```

#### Model Training

```python
from src.models.traditional import TraditionalClassifier
from src.models.deep_learning import SentenceTransformerClassifier
from src.core.types import AlgorithmType

# Traditional ML
model = TraditionalClassifier(
    algorithm=AlgorithmType.RANDOM_FOREST,
    random_state=42
)
model.fit(X_train, y_train)
predictions = model.predict(X_test)

# Deep Learning
dl_model = SentenceTransformerClassifier()
dl_model.fit(train_texts, y_train)
dl_predictions = dl_model.predict(test_texts)
```

#### Evaluation

```python
from src.evaluation.metrics import MetricsCalculator

calculator = MetricsCalculator()
metrics = calculator.calculate_multilabel(
    y_true=y_test,
    y_pred=predictions,
    label_names=['bug', 'enhancement', 'question', 'documentation']
)

print(f"Hamming Loss: {metrics['hamming_loss']:.4f}")
print(f"Micro F1: {metrics['micro_f1']:.4f}")
print(f"Macro F1: {metrics['macro_f1']:.4f}")
```

#### Visualization

```python
from src.visualization.plots import ResultsPlotter
from src.visualization.exporters import ResultsExporter

# Create plots
plotter = ResultsPlotter(output_dir='output')
# Add plotting methods...

# Export results
exporter = ResultsExporter(output_dir='output')
exporter.export_to_csv(results, 'final_results.csv')
```

## Testing

### Run All Tests

```bash
pytest tests/
```

### Run Specific Test Files

```bash
pytest tests/test_models.py
pytest tests/test_features.py
```

### Run with Coverage

```bash
pytest --cov=src tests/
```

## Code Quality

### Format Code

```bash
black src/ tests/
```

### Lint Code

```bash
flake8 src/ tests/
```

### Type Checking

```bash
mypy src/
```

## Git Workflow

### Initial Commit

```bash
git add .
git commit -m "Initial commit: Complete issue classification system"
```

### Regular Commits

```bash
# Add specific files
git add src/models/traditional.py
git commit -m "Add Random Forest classifier with hyperparameter tuning"

# Add all changes
git add .
git commit -m "Implement evaluation metrics for multi-label classification"
```

### Check Status

```bash
git status
git log --oneline --graph
```

### Create Branches

```bash
# Create feature branch
git checkout -b feature/deep-learning

# Work on feature...
git add .
git commit -m "Implement Sentence Transformer model"

# Merge back to main
git checkout main
git merge feature/deep-learning
```

## Generating the Report

### Compile LaTeX

```bash
cd docs/
pdflatex report.tex
bibtex report
pdflatex report.tex
pdflatex report.tex
```

### View PDF

```bash
# Linux
xdg-open report.pdf

# macOS
open report.pdf

# Windows
start report.pdf
```

## Troubleshooting

### Installation Issues

If you encounter dependency issues:

```bash
# Update pip
pip install --upgrade pip

# Install from requirements
pip install -r requirements.txt --no-cache-dir
```

### Memory Issues

If running out of memory with large datasets:

```python
# Reduce feature size
feature_config = FeatureConfig(
    max_tfidf_features=1000,  # Reduced from 5000
    ngram_range=(1, 2)        # Reduced from (1, 3)
)
```

### GPU Issues (for Deep Learning)

```python
# Check PyTorch GPU availability
import torch
print(torch.cuda.is_available())

# Force CPU usage if needed
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
```

## Performance Tips

### Faster Training

1. Use fewer features: `max_tfidf_features=1000`
2. Use smaller n-gram range: `ngram_range=(1, 2)`
3. Reduce cross-validation folds: `cv_folds=3`
4. Use simpler models first (Logistic Regression, Naive Bayes)

### Better Accuracy

1. Increase features: `max_tfidf_features=10000`
2. Use larger n-gram range: `ngram_range=(1, 4)`
3. Add more metadata features
4. Use ensemble methods
5. Try deep learning models

## Common Tasks

### Add a New Model

1. Create class in `src/models/` inheriting from `BaseClassifier`
2. Implement `fit()` and `predict()` methods
3. Add to pipeline in `orchestrator.py`
4. Update `AlgorithmType` enum in `src/core/types.py`

### Add a New Feature

1. Create feature extractor in `src/features/`
2. Implement `fit_transform()` and `transform()` methods
3. Add to feature extraction pipeline in `orchestrator.py`

### Add a New Metric

1. Add calculation in `src/evaluation/metrics.py`
2. Update `calculate_multilabel()` method
3. Update result export and visualization

## Contact

For questions or issues:
- Email: [your-email@univaq.it]
- GitHub Issues: [repository-url]/issues
