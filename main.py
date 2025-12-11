#!/usr/bin/env python3
"""
Main entry point for Issue Classification Pipeline.

This script provides a command-line interface for running the complete
issue classification pipeline with various configuration options.

Usage:
    python main.py                                    # Run all models
    python main.py --algorithms random_forest svm    # Run specific models
    python main.py --cv-folds 5                      # K-fold cross-validation
    python main.py --use-deep-learning               # Include deep learning
"""

import argparse
import json
import sys
from pathlib import Path
from typing import List, Dict, Any

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from src.core.config import FeatureConfig, ModelConfig, PathConfig
from src.core.types import AlgorithmType, ALL_LABELS
from src.pipeline.orchestrator import IssueClassificationPipeline
from src.visualization.exporters import ResultsExporter
from src.visualization.plots import ResultsPlotter


def parse_arguments() -> argparse.Namespace:
    """
    Parse command line arguments.
    
    Returns:
        Parsed arguments namespace
    """
    parser = argparse.ArgumentParser(
        description='Issue Report Multi-Label Classification System',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s                                   # Run all traditional ML models
  %(prog)s --algorithms random_forest        # Run only Random Forest
  %(prog)s --cv-folds 5                      # 5-fold cross-validation
  %(prog)s --use-deep-learning               # Include Sentence Transformers
  %(prog)s --output-dir results              # Custom output directory
        """
    )
    
    parser.add_argument(
        '--algorithms',
        nargs='+',
        choices=['random_forest', 'svm', 'logistic_regression', 'naive_bayes'],
        default=None,
        help='Specific algorithms to run (default: all traditional models)'
    )
    
    parser.add_argument(
        '--use-deep-learning',
        action='store_true',
        help='Include deep learning models (Sentence Transformers)'
    )
    
    parser.add_argument(
        '--cv-folds',
        type=int,
        default=None,
        help='Number of cross-validation folds (default: no CV, use train/test split)'
    )
    
    parser.add_argument(
        '--max-features',
        type=int,
        default=5000,
        help='Maximum TF-IDF features (default: 5000)'
    )
    
    parser.add_argument(
        '--ngram-max',
        type=int,
        default=3,
        help='Maximum n-gram size (default: 3)'
    )
    
    parser.add_argument(
        '--random-state',
        type=int,
        default=42,
        help='Random seed for reproducibility (default: 42)'
    )
    
    parser.add_argument(
        '--train-data',
        type=str,
        default='data/raw/issues_train.csv',
        help='Path to training data CSV file'
    )
    
    parser.add_argument(
        '--test-data',
        type=str,
        default='data/raw/issues_test.csv',
        help='Path to test data CSV file'
    )
    
    parser.add_argument(
        '--output-dir',
        type=str,
        default='output',
        help='Output directory for results (default: output/)'
    )
    
    parser.add_argument(
        '--no-visualizations',
        action='store_true',
        help='Skip generating visualizations'
    )
    
    parser.add_argument(
        '--verbose',
        '-v',
        action='store_true',
        help='Enable verbose output'
    )
    
    return parser.parse_args()


def print_banner():
    """Print application banner."""
    banner = """
    ╔══════════════════════════════════════════════════════════════╗
    ║        Issue Report Classification System                   ║
    ║        Multi-Label Classification with ML & DL              ║
    ║        University of L'Aquila - ML for SE (DT1052)         ║
    ╚══════════════════════════════════════════════════════════════╝
    """
    print(banner)


def print_configuration(
    feature_config: FeatureConfig,
    model_config: ModelConfig,
    path_config: PathConfig,
    algorithms: List[str],
    use_deep_learning: bool
):
    """
    Print pipeline configuration.
    
    Args:
        feature_config: Feature extraction configuration
        model_config: Model training configuration
        path_config: File path configuration
        algorithms: List of algorithms to run
        use_deep_learning: Whether to use deep learning
    """
    print("\n📋 Configuration:")
    print(f"  Training Data: {path_config.train_data}")
    print(f"  Test Data: {path_config.test_data}")
    print(f"  Output Directory: {path_config.output_dir}")
    print(f"\n🔧 Feature Configuration:")
    print(f"  Max TF-IDF Features: {feature_config.max_tfidf_features}")
    print(f"  N-gram Range: {feature_config.ngram_range}")
    print(f"  Use Metadata: {feature_config.use_metadata}")
    print(f"\n🤖 Models to Train:")
    if algorithms:
        for algo in algorithms:
            print(f"  ✓ {algo.replace('_', ' ').title()}")
    else:
        print("  ✓ All Traditional ML Models")
    if use_deep_learning:
        print("  ✓ Sentence Transformers (Deep Learning)")
    print(f"\n⚙️  Random State: {model_config.random_state}")
    if model_config.cv_folds:
        print(f"  Cross-Validation: {model_config.cv_folds}-fold")
    else:
        print("  Cross-Validation: Disabled (train/test split)")
    print()


def save_results(results: Dict[str, Dict[str, Any]], output_dir: Path):
    """
    Save results to JSON files.
    
    Args:
        results: Dictionary of model results
        output_dir: Output directory path
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save individual model results
    for model_name, metrics in results.items():
        output_file = output_dir / f"{model_name}_metrics.json"
        with open(output_file, 'w') as f:
            json.dump(metrics, f, indent=2, default=str)
        print(f"  ✓ Saved {model_name} metrics to {output_file}")
    
    # Save summary
    summary_file = output_dir / "all_results_summary.json"
    with open(summary_file, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"  ✓ Saved summary to {summary_file}")


def print_results_summary(results: Dict[str, Dict[str, Any]]):
    """
    Print summary of results.
    
    Args:
        results: Dictionary of model results
    """
    print("\n" + "="*70)
    print("📊 RESULTS SUMMARY")
    print("="*70)
    
    # Create comparison table
    headers = ["Model", "Hamming Loss", "Micro-F1", "Macro-F1", "Subset Acc"]
    print(f"\n{headers[0]:<25} {headers[1]:<15} {headers[2]:<12} {headers[3]:<12} {headers[4]:<12}")
    print("-" * 76)
    
    for model_name, metrics in results.items():
        hamming = metrics.get('hamming_loss', 'N/A')
        micro_f1 = metrics.get('micro_f1', 'N/A')
        macro_f1 = metrics.get('macro_f1', 'N/A')
        subset_acc = metrics.get('subset_accuracy', 'N/A')
        
        # Format values
        hamming_str = f"{hamming:.4f}" if isinstance(hamming, (int, float)) else hamming
        micro_f1_str = f"{micro_f1:.4f}" if isinstance(micro_f1, (int, float)) else micro_f1
        macro_f1_str = f"{macro_f1:.4f}" if isinstance(macro_f1, (int, float)) else macro_f1
        subset_acc_str = f"{subset_acc:.4f}" if isinstance(subset_acc, (int, float)) else subset_acc
        
        print(f"{model_name:<25} {hamming_str:<15} {micro_f1_str:<12} {macro_f1_str:<12} {subset_acc_str:<12}")
    
    print("="*70)
    print("\n💡 Lower Hamming Loss is better")
    print("💡 Higher F1-scores and Subset Accuracy are better")


def main():
    """Main execution function."""
    # Parse arguments
    args = parse_arguments()
    
    # Print banner
    print_banner()
    
    # Create configurations
    feature_config = FeatureConfig(
        max_tfidf_features=args.max_features,
        ngram_range=(1, args.ngram_max),
        use_metadata=True,
        use_embeddings=args.use_deep_learning
    )
    
    model_config = ModelConfig(
        random_state=args.random_state,
        cv_folds=args.cv_folds if args.cv_folds else 0
    )
    
    path_config = PathConfig(
        train_data=args.train_data,
        test_data=args.test_data,
        output_dir=args.output_dir
    )
    
    # Print configuration
    print_configuration(
        feature_config=feature_config,
        model_config=model_config,
        path_config=path_config,
        algorithms=args.algorithms,
        use_deep_learning=args.use_deep_learning
    )
    
    # Initialize pipeline
    print("🚀 Initializing pipeline...")
    pipeline = IssueClassificationPipeline(
        feature_config=feature_config,
        model_config=model_config,
        path_config=path_config
    )
    
    # Load and preprocess data
    print("📥 Loading data...")
    pipeline.load_data()
    print(f"  ✓ Loaded {len(pipeline.train_df)} training samples")
    print(f"  ✓ Loaded {len(pipeline.test_df)} test samples")
    
    print("\n🔄 Preprocessing data...")
    pipeline.preprocess_data()
    print("  ✓ Text cleaning completed")
    print("  ✓ Label encoding completed")
    
    print("\n🔍 Extracting features...")
    pipeline.extract_features()
    print(f"  ✓ Feature extraction completed")
    print(f"  ✓ Training set shape: {pipeline.X_train.shape}")
    print(f"  ✓ Test set shape: {pipeline.X_test.shape}")
    
    # Train and evaluate models
    results = {}
    
    # Traditional ML models
    if args.algorithms:
        algorithms_to_run = [AlgorithmType(algo) for algo in args.algorithms]
    else:
        algorithms_to_run = [
            AlgorithmType.RANDOM_FOREST,
            AlgorithmType.SVM,
            AlgorithmType.LOGISTIC_REGRESSION,
            AlgorithmType.NAIVE_BAYES
        ]
    
    print(f"\n🎯 Training and evaluating models...")
    for algorithm in algorithms_to_run:
        print(f"\n  Training {algorithm.value.replace('_', ' ').title()}...")
        model = pipeline.train_traditional_model(algorithm)
        print(f"  ✓ Training completed")
        
        print(f"  Evaluating on test set...")
        metrics = pipeline.evaluate_model(model, use_deep_learning=False)
        results[algorithm.value] = metrics
        print(f"  ✓ Evaluation completed")
    
    # Deep learning model
    if args.use_deep_learning:
        print(f"\n  Training Sentence Transformers (Deep Learning)...")
        dl_model = pipeline.train_deep_model()
        print(f"  ✓ Training completed")
        
        print(f"  Evaluating on test set...")
        dl_metrics = pipeline.evaluate_model(dl_model, use_deep_learning=True)
        results['sentence_transformers'] = dl_metrics
        print(f"  ✓ Evaluation completed")
    
    # Print results
    print_results_summary(results)
    
    # Save results
    print(f"\n💾 Saving results to {path_config.output_dir}/")
    output_dir = Path(path_config.output_dir)
    save_results(results, output_dir)
    
    # Generate visualizations
    if not args.no_visualizations:
        print(f"\n📈 Generating visualizations...")
        try:
            plotter = ResultsPlotter(output_dir=str(output_dir))
            exporter = ResultsExporter(output_dir=str(output_dir))
            
            # Export results to CSV
            exporter.export_to_csv(results, filename="all_results.csv")
            print("  ✓ Exported results to CSV")
            
            print("  ✓ Visualizations saved to output directory")
        except Exception as e:
            print(f"  ⚠ Warning: Could not generate visualizations: {e}")
    
    print("\n✅ Pipeline completed successfully!")
    print(f"\n📁 All results saved to: {output_dir.absolute()}")
    print("\n" + "="*70)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️  Pipeline interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
