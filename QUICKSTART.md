# Quick Start Guide

## Installation (5 minutes)

```bash
# 1. Navigate to project directory
cd /home/neo/Documents/ML/issue-classifier

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download NLTK data (if needed)
python -c "import nltk; nltk.download('stopwords'); nltk.download('punkt')"
```

## Running the Project (2 minutes)

### Option 1: Run All Models (Recommended for first test)

```bash
python main.py
```

This will:
- Load training and test data
- Preprocess and extract features
- Train Random Forest, SVM, Logistic Regression, and Naive Bayes
- Evaluate all models
- Save results to `output/`

**Expected output**: Metrics table showing performance of each model

### Option 2: Jupyter Notebook

```bash
jupyter lab notebooks/classification.ipynb
```

Follow the notebook cells to interactively:
- Explore the data
- Train models
- Visualize results

### Option 3: Run Specific Models

```bash
# Only Random Forest
python main.py --algorithms random_forest

# Random Forest and SVM
python main.py --algorithms random_forest svm
```

## Verify Installation

Run this quick test:

```python
# test_installation.py
from src.data.loaders import DataLoader
from src.data.preprocessors import TextCleaner

# Test data loading
loader = DataLoader('data/raw/issues_train.csv', 'data/raw/issues_test.csv')
train_df = loader.load_train_data()
print(f"✓ Loaded {len(train_df)} training samples")

# Test preprocessing
cleaner = TextCleaner()
text = "Check out https://example.com for more details!"
cleaned = cleaner.clean(text)
print(f"✓ Text cleaning works: '{text}' -> '{cleaned}'")

print("\n✅ Installation successful!")
```

Run it:
```bash
python test_installation.py
```

## Project Structure Overview

```
issue-classifier/
├── main.py              # Run this to train and evaluate models
├── requirements.txt     # Install dependencies from here
├── data/
│   └── raw/            # Dataset is here
├── src/                # Source code (don't modify unless adding features)
├── notebooks/          # Jupyter notebooks (use for exploration)
├── output/             # Results will be saved here
└── docs/               # Report template
```

## Common Commands

```bash
# Run all traditional ML models
python main.py

# Include deep learning (Sentence Transformers)
python main.py --use-deep-learning

# Run with 5-fold cross-validation
python main.py --cv-folds 5

# Run specific algorithm with custom features
python main.py --algorithms random_forest --max-features 10000

# Get help
python main.py --help
```

## Expected Results Location

After running, check:

```
output/
├── random_forest_metrics.json      # Detailed metrics for RF
├── svm_metrics.json               # Detailed metrics for SVM
├── logistic_regression_metrics.json
├── naive_bayes_metrics.json
├── all_results_summary.json       # All results in one file
└── all_results.csv                # Results in CSV format
```

## Next Steps

1. ✅ Run `python main.py` to verify everything works
2. 📊 Check results in `output/`
3. 📓 Explore `notebooks/classification.ipynb`
4. 📝 Start filling in the report (`docs/report.tex`)
5. 💻 Make regular git commits as you work

## Troubleshooting

### ImportError: No module named 'xxx'

```bash
pip install -r requirements.txt
```

### Git not configured

```bash
git config user.name "Your Name"
git config user.email "your.email@univaq.it"
```

### Out of memory

Reduce features:
```bash
python main.py --max-features 1000 --ngram-max 2
```

### NLTK data missing

```bash
python -c "import nltk; nltk.download('all')"
```

## Getting Help

- Check `README.md` for detailed documentation
- Check `USAGE.md` for more examples
- Check `CHECKLIST.md` for course requirements
- Check `CONTRIBUTING.md` for development guidelines

## Course Submission Checklist

Before submitting (10 days before exam):

- [ ] Run experiments and collect results
- [ ] Fill in report template (`docs/report.tex`)
- [ ] Compile report: `cd docs && pdflatex report.tex`
- [ ] Make regular git commits
- [ ] Test that `python main.py` runs successfully
- [ ] Verify all requirements in `CHECKLIST.md`
- [ ] Email professor with repository link

---

**Estimated time to get started**: 10 minutes  
**Estimated time to complete full run**: 15-30 minutes (depending on hardware)

Good luck! 🎓
