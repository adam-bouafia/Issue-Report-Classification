# Contributing to Issue Report Classification

This document provides guidelines for contributing to this project as part of the ML for Software Engineering course.

## Project Structure

The project follows a modular architecture. Please maintain this structure when adding new features.

```
src/
├── core/          # Configuration and type definitions
├── data/          # Data loading and storage
├── features/      # Feature extraction
├── models/        # ML/DL model implementations
├── evaluation/    # Metrics and evaluation
├── visualization/ # Plots and exports
└── pipeline/      # Orchestration
```

## Coding Standards

### Python Style Guide

Follow PEP 8 conventions:

- Use 4 spaces for indentation (no tabs)
- Maximum line length: 88 characters (Black formatter default)
- Use descriptive variable names
- Add docstrings to all functions and classes
- Use type hints for function parameters and return values

### Example Function

```python
def calculate_f1_score(
    precision: float,
    recall: float
) -> float:
    """
    Calculate F1 score from precision and recall.
    
    Args:
        precision: Precision value between 0 and 1
        recall: Recall value between 0 and 1
    
    Returns:
        F1 score between 0 and 1
    
    Raises:
        ValueError: If precision or recall are out of range
    """
    if not (0 <= precision <= 1 and 0 <= recall <= 1):
        raise ValueError("Precision and recall must be between 0 and 1")
    
    if precision + recall == 0:
        return 0.0
    
    return 2 * (precision * recall) / (precision + recall)
```

### Documentation Requirements

1. **Module Docstrings**: Each Python file should have a docstring explaining its purpose
2. **Class Docstrings**: Describe the class purpose and main responsibilities
3. **Function Docstrings**: Use Google-style docstrings with Args, Returns, and Raises sections
4. **Inline Comments**: Explain complex logic, but avoid obvious comments

### Type Hints

Use type hints for all function signatures:

```python
from typing import List, Dict, Tuple, Optional
import numpy as np
from numpy.typing import NDArray

def preprocess_data(
    texts: List[str],
    labels: NDArray[np.int32],
    max_length: Optional[int] = None
) -> Tuple[List[str], NDArray[np.int32]]:
    """Preprocess text data."""
    # Implementation
    return processed_texts, labels
```

## Git Workflow

### Commit Messages

Write clear, descriptive commit messages:

```bash
# Good
git commit -m "Add Random Forest hyperparameter tuning with GridSearchCV"
git commit -m "Fix label encoding for multi-label classification"
git commit -m "Implement cross-validation evaluation pipeline"

# Bad
git commit -m "update"
git commit -m "fix bug"
git commit -m "changes"
```

### Commit Message Format

```
[Component] Brief description (50 chars or less)

Detailed explanation if needed (wrap at 72 chars).
- Bullet points for multiple changes
- Reference issue numbers if applicable

Fixes #123
```

Examples:
```
[Models] Add SVM classifier with linear kernel

- Implement LinearSVC from scikit-learn
- Add hyperparameter tuning with cross-validation
- Update tests for new model

[Features] Improve TF-IDF feature extraction

- Increase max_features to 10000
- Add sublinear_tf scaling
- Remove stop words for better performance

[Docs] Update README with installation instructions
```

### Branch Strategy

For larger features, use branches:

```bash
# Create feature branch
git checkout -b feature/sentence-transformers

# Make changes and commit
git add src/models/deep_learning.py
git commit -m "[Models] Add Sentence Transformer implementation"

# Push to remote
git push -u origin feature/sentence-transformers

# After completion, merge to main
git checkout main
git merge feature/sentence-transformers
```

### Frequency of Commits

Commit **regularly** (at least daily during active development):

- After completing a logical unit of work
- Before switching to a different task
- At the end of each coding session
- When tests pass

This creates a clear history showing individual contributions.

## Code Review Checklist

Before committing:

- [ ] Code follows PEP 8 style guidelines
- [ ] All functions have docstrings
- [ ] Type hints are present
- [ ] Code is commented where necessary
- [ ] Tests pass (if applicable)
- [ ] No debugging print statements left in code
- [ ] Imports are organized (stdlib, third-party, local)
- [ ] No unused imports or variables

## Testing

### Writing Tests

Create tests in the `tests/` directory:

```python
# tests/test_preprocessors.py
import pytest
from src.data.preprocessors import TextCleaner

def test_text_cleaner_removes_urls():
    """Test that URLs are removed from text."""
    cleaner = TextCleaner()
    text = "Check https://example.com for details"
    result = cleaner.clean(text)
    assert "https://" not in result
    assert "example.com" not in result

def test_text_cleaner_lowercases():
    """Test that text is converted to lowercase."""
    cleaner = TextCleaner()
    text = "THIS IS UPPERCASE"
    result = cleaner.clean(text)
    assert result == result.lower()
```

### Running Tests

```bash
# Run all tests
pytest tests/

# Run specific test file
pytest tests/test_preprocessors.py

# Run with verbose output
pytest -v tests/

# Run with coverage
pytest --cov=src tests/
```

## Adding New Features

### Adding a New Model

1. Create a new class in `src/models/`
2. Inherit from `BaseClassifier`
3. Implement required methods
4. Add to the pipeline
5. Update documentation

Example:

```python
# src/models/traditional.py

from src.models.base import BaseClassifier
from sklearn.ensemble import GradientBoostingClassifier

class GradientBoostingClassifierWrapper(BaseClassifier):
    """Gradient Boosting classifier for multi-label classification."""
    
    def __init__(self, **kwargs):
        """Initialize classifier."""
        self.model = GradientBoostingClassifier(**kwargs)
    
    def fit(self, X, y):
        """Train the model."""
        self.model.fit(X, y)
        return self
    
    def predict(self, X):
        """Make predictions."""
        return self.model.predict(X)
```

### Adding a New Feature Extractor

1. Create a new class in `src/features/`
2. Implement `fit_transform()` and `transform()` methods
3. Add to feature extraction pipeline
4. Document the new features

Example:

```python
# src/features/code_features.py

import numpy as np
import re

class CodeFeatureExtractor:
    """Extract features related to code in issue text."""
    
    def fit_transform(self, texts):
        """Fit and extract features."""
        return self.transform(texts)
    
    def transform(self, texts):
        """Extract code-related features."""
        features = []
        for text in texts:
            # Count code blocks
            code_blocks = len(re.findall(r'```[\s\S]*?```', text))
            # Count inline code
            inline_code = len(re.findall(r'`[^`]+`', text))
            # Has stack trace
            has_traceback = int('Traceback' in text)
            
            features.append([code_blocks, inline_code, has_traceback])
        
        return np.array(features)
```

## Code Formatting

### Using Black

Format all Python files before committing:

```bash
# Format entire project
black src/ tests/

# Check what would be formatted
black --check src/ tests/

# Format specific file
black src/models/traditional.py
```

### Using Flake8

Check for style issues:

```bash
# Check all files
flake8 src/ tests/

# Check specific file
flake8 src/models/traditional.py
```

## Team Collaboration

### Individual Contributions

Each team member should:

1. **Work on separate features** to avoid merge conflicts
2. **Commit with your own git identity**:
   ```bash
   git config user.name "Your Name"
   git config user.email "your.email@univaq.it"
   ```
3. **Make regular commits** to show your contribution
4. **Document your work** in the report

### Division of Work

Example division (adjust based on your team):

- **Member 1**: Data preprocessing, feature engineering, documentation
- **Member 2**: Traditional ML models, hyperparameter tuning
- **Member 3**: Deep learning models, evaluation metrics, visualization

### Communication

- Use clear commit messages to communicate what you've done
- Update the team on your progress
- Report blockers or issues early
- Review each other's code before major commits

## Report Writing

### LaTeX Guidelines

When updating the report (`docs/report.tex`):

1. **Compile regularly** to check for errors
2. **Use proper citations**: Add references to `\begin{thebibliography}`
3. **Include figures**: Save in `docs/figures/` and reference properly
4. **Complete all [COMPLETE] sections** with your results
5. **Proofread** before final submission

### Figures and Tables

```latex
\begin{figure}[H]
    \centering
    \includegraphics[width=0.8\textwidth]{confusion_matrix.png}
    \caption{Confusion Matrix for Random Forest Model}
    \label{fig:confusion_rf}
\end{figure}

\begin{table}[H]
\centering
\caption{Model Performance Comparison}
\label{tab:results}
\begin{tabular}{lccc}
\toprule
\textbf{Model} & \textbf{Precision} & \textbf{Recall} & \textbf{F1-Score} \\
\midrule
Random Forest & 0.85 & 0.83 & 0.84 \\
SVM & 0.82 & 0.80 & 0.81 \\
\bottomrule
\end{tabular}
\end{table}
```

## Common Issues

### Merge Conflicts

If you encounter merge conflicts:

```bash
# Update your local repository
git pull origin main

# Resolve conflicts in the affected files
# Look for <<<<<<, ======, >>>>>>

# After resolving, add and commit
git add .
git commit -m "Resolve merge conflicts"
```

### Import Errors

If you get import errors:

```python
# Add this at the top of scripts
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
```

### Large Files

Avoid committing large files (models, datasets):

```bash
# Already in .gitignore:
# - models/saved/*.pkl
# - models/saved/*.pt
# - data/processed/*.csv (optional)
```

## Questions?

If you have questions:

1. Check this document
2. Review the README.md and USAGE.md
3. Look at existing code examples
4. Ask the course instructor or TAs
5. Open a GitHub Issue (if repository is set up)

## Acknowledgments

Remember to acknowledge:
- Course instructor: Dr. Phuong Nguyen
- Dataset providers: NLBSE'24
- Any libraries or tools used
- Team members' specific contributions

---

**Remember**: Clear git history showing individual contributions is essential for course evaluation!
