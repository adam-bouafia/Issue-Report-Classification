# Issue Report Classification

**Read online:** [adam-bouafia.github.io/Issue-Report-Classification](https://adam-bouafia.github.io/Issue-Report-Classification/)

**Machine Learning for Software Engineering (DT1052)**  
**Academic Year: 2025-2026**  
**University of L'Aquila**

## Project Overview

This project implements a multi-label classification system for GitHub issue reports using both traditional Machine Learning and Deep Learning approaches. The system classifies issues into multiple categories based on the NLBSE'24 tool competition dataset.

### Dataset

- **Source**: NLBSE'24 Tool Competition on Issue Report Classification
- **Size**: 3,000 samples
- **Website**: https://nlbse2024.github.io/tools/
- **Task**: Multi-label classification of GitHub issue reports

## Project Structure

```
issue-classifier/
├── data/
│   ├── raw/                    # Original datasets
│   │   ├── issues_train.csv   # Training data (3000 samples)
│   │   └── issues_test.csv    # Test data
│   └── processed/              # Processed data with features
├── src/
│   ├── core/                   # Core configurations and types
│   │   ├── config.py          # System configuration
│   │   └── types.py           # Type definitions and constants
│   ├── data/                   # Data management layer
│   │   ├── loaders.py         # Load data from files
│   │   ├── storage.py         # Persistence abstraction (file/memory)
│   │   └── preprocessors.py   # Text cleaning and encoding
│   ├── features/               # Feature extraction
│   │   ├── tfidf_features.py  # TF-IDF extraction
│   │   └── metadata_features.py # Metadata feature extraction
│   ├── models/                 # Model implementations
│   │   ├── traditional.py     # Traditional ML (Random Forest, Naive Bayes)
│   │   └── deep_learning.py   # Sentence Transformers + Logistic Regression
│   ├── evaluation/             # Evaluation metrics
│   │   └── metrics.py         # Multi-label metrics calculation
│   ├── visualization/          # Results visualization
│   │   ├── plots.py           # Plotting utilities
│   │   └── exporters.py       # Export results
│   └── pipeline/               # Pipeline orchestration
│       └── orchestrator.py    # Main pipeline workflow
├── notebooks/
│   └── classification.ipynb   # Interactive Jupyter notebook
├── output/                     # Results and visualizations
├── models/                     # Saved model checkpoints
├── docs/                       # Documentation and report
│   └── issue_Report_Classification_Adam_Bouafia.pdf             # project report
├── main.py                     # Main entry point for CLI execution
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```

## Features

### Data Management Architecture

The project follows a **flexible persistence layer design** that supports both:
- **Memory-based storage**: Fast in-memory operations for development
- **File-based storage**: Persistent storage using CSV files

The abstraction layer (`src/data/storage.py`) allows switching between persistence modes with minimal code changes, keeping business logic independent from storage implementation.

### Implemented Models

#### Traditional Machine Learning:
- Random Forest Classifier
- Naive Bayes

#### Deep Learning:
- Sentence Transformers with Logistic Regression (all-MiniLM-L6-v2)
- Pre-trained embeddings for semantic understanding

### Feature Engineering

1. **TF-IDF Features**:
   - N-gram range: (1, 3)
   - Max features: 5000
   - Applied to combined title + body text

2. **Metadata Features**:
   - Title length
   - Body length
   - Code block presence
   - URL presence
   - Special character counts

### Evaluation Metrics

Multi-label classification metrics:
- **Hamming Loss**: Fraction of labels incorrectly predicted
- **Precision, Recall, F1-score**: Per-label and micro/macro/weighted averages
- **Subset Accuracy**: Exact match of label sets
- **Jaccard Score**: Similarity between predicted and true label sets

## Installation

### Prerequisites

- Python 3.8+
- pip package manager
- (Optional) Virtual environment

### Setup

1. **Clone the repository**:
```bash
git clone https://github.com/adam-bouafia/-Issue-Report-Classification.git
cd issue-classifier
```

2. **Create virtual environment** (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**:
```bash
pip install -r requirements.txt
```

4. **Download NLTK data** (if using text preprocessing):
```python
python -c "import nltk; nltk.download('stopwords'); nltk.download('punkt')"
```

## Usage

### Command Line Interface

Run the complete pipeline with all models:

```bash
python main.py
```

Run specific algorithms:

```bash
python main.py --algorithms random_forest naive_bayes
```

Run with k-fold cross-validation:

```bash
python main.py --cv-folds 5
```

Enable deep learning models:

```bash
python main.py --use-deep-learning
```

### Jupyter Notebook

For interactive exploration and analysis:

```bash
jupyter lab notebooks/classification.ipynb
```

### Programmatic Usage

```python
from src.pipeline.orchestrator import IssueClassificationPipeline
from src.core.config import FeatureConfig, ModelConfig, PathConfig
from src.core.types import AlgorithmType

# Configure pipeline
feature_config = FeatureConfig(max_tfidf_features=5000, ngram_range=(1, 3))
model_config = ModelConfig(random_state=42, cv_folds=5)
path_config = PathConfig()

# Initialize and run
pipeline = IssueClassificationPipeline(
    feature_config=feature_config,
    model_config=model_config,
    path_config=path_config
)

results = pipeline.run_full_pipeline()
```

## Design Principles

### Modularity and Flexibility

The codebase is organized into distinct modules with clear responsibilities:
- **Data layer**: Handles loading and persistence (file/memory abstraction)
- **Feature layer**: Extracts features independently
- **Model layer**: Implements different algorithms
- **Evaluation layer**: Calculates metrics
- **Visualization layer**: Creates plots and exports results

### Persistence Layer Abstraction

The `storage.py` module provides an abstract interface for data persistence:

```python
class DataStorage(ABC):
    @abstractmethod
    def load_data(self) -> pd.DataFrame:
        pass
    
    @abstractmethod
    def save_data(self, data: pd.DataFrame) -> None:
        pass
```

Two implementations:
- `FileStorage`: CSV file-based persistence
- `MemoryStorage`: In-memory dictionary storage

Switching between them requires only configuration changes, not business logic modifications.

## Code Conventions

The project follows Python best practices:

- **PEP 8**: Code style guidelines
- **Type hints**: Full type annotations for better IDE support
- **Docstrings**: Comprehensive documentation for all classes and functions
- **Modular design**: Clear separation of concerns
- **DRY principle**: Reusable components throughout

## Evaluation Approach

### K-Fold Cross-Validation

The project implements k-fold cross-validation (default k=5) to ensure robust evaluation:

```python
from sklearn.model_selection import StratifiedKFold

# Split data into k folds
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Train and evaluate on each fold
for train_idx, val_idx in skf.split(X, y):
    X_train, X_val = X[train_idx], X[val_idx]
    y_train, y_val = y[train_idx], y[val_idx]
    # Train and evaluate...
```

### Baseline Comparison

Results are compared against the NLBSE'24 baseline (Sentence Transformers):
- Pre-trained `all-MiniLM-L6-v2` model
- Fine-tuned on training data
- Evaluated using same metrics

## Results

Results are automatically saved to the `output/` directory:
- `all_results.csv`: Complete metrics for all models
- `{model}_metrics.json`: Detailed metrics per model
- Visualizations: Confusion matrices, performance comparisons

## Development

### Running Tests

```bash
pytest tests/
```

### Code Formatting

```bash
black src/
flake8 src/
```

### Adding New Models

1. Inherit from `BaseClassifier` in `src/models/base.py`
2. Implement `fit()` and `predict()` methods
3. Add to the pipeline in `orchestrator.py`

## Contributing

This project is part of an academic course. Contributions are tracked via Git commits to verify individual contributions.

### Git Workflow

1. Commit regularly with descriptive messages
2. Use branches for major features
3. Each team member's contributions should be clearly visible in git history

```bash
git add .
git commit -m "Implement Random Forest classifier with hyperparameter tuning"
git push origin main
```


## Dependencies

Main libraries used:
- `numpy`, `pandas`: Data manipulation
- `scikit-learn`: Traditional ML models and metrics
- `torch`, `transformers`: Deep learning models
- `sentence-transformers`: Baseline models
- `matplotlib`, `seaborn`: Visualization
- `nltk`, `spacy`: NLP preprocessing
- `jupyter`: Interactive notebooks

See `requirements.txt` for complete list with versions.

## License

This project is created for educational purposes as part of the Machine Learning for Software Engineering course at University of L'Aquila.

## Authors

Adam Bouafia  
Email: adam.bouafia@student.univaq.it

## Acknowledgments

- Dr. Phuong Nguyen for course instruction and guidance
- NLBSE'24 organizers for the dataset
- University of L'Aquila, DISIM Department

## References

1. NLBSE'24 Tool Competition: https://nlbse2024.github.io/tools/
2. Sentence-BERT: https://www.sbert.net/
3. Scikit-learn Documentation: https://scikit-learn.org/

---

**Last Updated**: December 2025
