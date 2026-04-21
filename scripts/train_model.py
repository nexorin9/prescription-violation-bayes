#!/usr/bin/env python3
"""Model training script for the prescription violation Bayesian classifier.

This script loads historical prescription data, extracts features, trains
a Naive Bayes classifier, validates performance, and saves the model.

Usage:
    python scripts/train_model.py
    python scripts/train_model.py --data-dir ./data --model-dir ./model
"""

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any, Tuple

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.prescription_parser import Prescription, PrescriptionParser
from src.features.prescription_features import (
    PrescriptionFeatureExtractor,
    encode_prescription,
)
from src.models.bayesian_classifier import (
    NaiveBayesClassifier,
    load_training_data,
)


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Train the prescription violation Bayesian classifier"
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data",
        help="Directory containing training data (default: data)",
    )
    parser.add_argument(
        "--model-dir",
        type=str,
        default="model",
        help="Directory to save trained model (default: model)",
    )
    parser.add_argument(
        "--test-split",
        type=float,
        default=0.2,
        help="Proportion of data for testing (default: 0.2)",
    )
    parser.add_argument(
        "--no-scaling",
        action="store_true",
        help="Disable feature scaling",
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)",
    )
    return parser.parse_args()


def load_data(data_dir: str) -> Tuple[List[Prescription], Dict[str, bool]]:
    """Load prescription data and violation labels.

    Args:
        data_dir: Directory containing prescriptions.csv and rule_violations.json

    Returns:
        Tuple of (prescriptions list, violation labels dict)
    """
    data_path = Path(data_dir)

    prescriptions_csv = data_path / "prescriptions.csv"
    violations_json = data_path / "rule_violations.json"

    if not prescriptions_csv.exists():
        raise FileNotFoundError(
            f"Prescriptions file not found: {prescriptions_csv}\n"
            "Run scripts/generate_mock_data.py first to generate training data."
        )

    if not violations_json.exists():
        raise FileNotFoundError(
            f"Violations file not found: {violations_json}\n"
            "Run scripts/generate_mock_data.py first to generate training data."
        )

    print(f"Loading prescriptions from {prescriptions_csv}...")
    prescriptions, violation_labels = load_training_data(
        str(prescriptions_csv), str(violations_json)
    )
    print(f"Loaded {len(prescriptions)} prescriptions")

    # Count violations
    num_violations = sum(1 for v in violation_labels.values() if v)
    num_normal = len(violation_labels) - num_violations
    print(f"  - Normal: {num_normal}")
    print(f"  - Violations: {num_violations}")
    print(f"  - Violation rate: {num_violations / len(violation_labels):.1%}")

    return prescriptions, violation_labels


def feature_extraction_pipeline(
    prescriptions: List[Prescription],
    violation_labels: Dict[str, bool],
) -> Tuple[Any, Any, Dict[str, Any]]:
    """Extract features from prescriptions for training.

    Args:
        prescriptions: List of parsed prescriptions
        violation_labels: Dict mapping prescription_id to has_violation

    Returns:
        Tuple of (feature_matrix X, label_vector y, extraction_summary)
    """
    print("\nExtracting features...")

    X_list = []
    y_list = []
    feature_extractor = PrescriptionFeatureExtractor()

    for prescription in prescriptions:
        prescription_id = prescription.prescription_id
        if prescription_id not in violation_labels:
            continue

        features = encode_prescription(prescription)
        X_list.append(features)
        y_list.append(1 if violation_labels[prescription_id] else 0)

    if not X_list:
        raise ValueError("No valid prescription-label pairs found for training")

    import numpy as np
    X = np.array(X_list, dtype=np.float64)
    y = np.array(y_list)

    summary = {
        "num_samples": len(X),
        "num_features": X.shape[1] if len(X.shape) > 1 else 0,
        "feature_names": feature_extractor.get_feature_names(),
        "class_distribution": {
            "normal": int(np.sum(y == 0)),
            "violation": int(np.sum(y == 1)),
        },
    }

    print(f"Feature matrix shape: {X.shape}")
    print(f"Features extracted: {summary['num_features']}")

    return X, y, summary


def train_and_validate(
    classifier: NaiveBayesClassifier,
    X_train: Any,
    y_train: Any,
    X_test: Any,
    y_test: Any,
) -> Dict[str, Any]:
    """Train the classifier and validate on test set.

    Args:
        classifier: NaiveBayesClassifier instance
        X_train: Training feature matrix
        y_train: Training labels
        X_test: Test feature matrix
        y_test: Test labels

    Returns:
        Validation results dictionary
    """
    print("\nTraining classifier...")

    # Train on full training set
    train_summary = classifier.train_from_arrays(X_train, y_train)
    print(f"Training complete: {train_summary}")

    # Evaluate on test set
    print("\nEvaluating on test set...")
    y_pred = classifier.model.predict(X_test)
    y_proba = classifier.model.predict_proba(X_test)

    import numpy as np

    # Calculate metrics
    accuracy = float(np.mean(y_pred == y_test))

    # Precision, recall, F1 for each class
    results = {
        "accuracy": accuracy,
        "train_samples": len(y_train),
        "test_samples": len(y_test),
    }

    for class_idx, class_name in [(0, "normal"), (1, "violation")]:
        class_mask = y_test == class_idx
        if class_mask.sum() > 0:
            true_positives = int(np.sum((y_pred == class_idx) & class_mask))
            predicted_positives = int(np.sum(y_pred == class_idx))
            actual_positives = int(np.sum(class_mask))

            precision = true_positives / predicted_positives if predicted_positives > 0 else 0.0
            recall = true_positives / actual_positives if actual_positives > 0 else 0.0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

            results[f"{class_name}_precision"] = precision
            results[f"{class_name}_recall"] = recall
            results[f"{class_name}_f1"] = f1

    # AUC
    try:
        from sklearn.metrics import roc_auc_score
        if len(np.unique(y_test)) > 1:
            auc = roc_auc_score(y_test, y_proba[:, 1])
            results["auc"] = auc
        else:
            results["auc"] = None
    except Exception:
        results["auc"] = None

    # Print results
    print(f"\nTest Set Results:")
    print(f"  Accuracy:  {results['accuracy']:.4f}")
    print(f"  AUC:       {results.get('auc', 'N/A')}")
    print(f"  Violation Precision: {results.get('violation_precision', 0):.4f}")
    print(f"  Violation Recall:    {results.get('violation_recall', 0):.4f}")
    print(f"  Violation F1:        {results.get('violation_f1', 0):.4f}")

    return results


def split_data(
    X: Any, y: Any, test_split: float, random_seed: int
) -> Tuple[Any, Any, Any, Any]:
    """Split data into train and test sets.

    Args:
        X: Feature matrix
        y: Label vector
        test_split: Proportion for testing
        random_seed: Random seed

    Returns:
        Tuple of (X_train, X_test, y_train, y_test)
    """
    import numpy as np

    np.random.seed(random_seed)
    n_samples = len(y)
    indices = np.random.permutation(n_samples)

    test_size = int(n_samples * test_split)
    test_indices = indices[:test_size]
    train_indices = indices[test_size:]

    X_train, X_test = X[train_indices], X[test_indices]
    y_train, y_test = y[train_indices], y[test_indices]

    print(f"\nData split:")
    print(f"  Training samples: {len(y_train)}")
    print(f"  Test samples: {len(y_test)}")

    return X_train, X_test, y_train, y_test


def save_model(
    classifier: NaiveBayesClassifier,
    model_dir: str,
    validation_results: Dict[str, Any],
    feature_summary: Dict[str, Any],
) -> None:
    """Save trained model and metadata.

    Args:
        classifier: Trained NaiveBayesClassifier
        model_dir: Directory to save model files
        validation_results: Validation metrics
        feature_summary: Feature extraction summary
    """
    model_path = Path(model_dir)
    model_path.mkdir(parents=True, exist_ok=True)

    # Save model
    model_file = model_path / "prescription_model.pkl"
    classifier.save(str(model_file))
    print(f"\nModel saved to {model_file}")

    # Save feature encoder (the feature extractor config)
    import pickle
    encoder_file = model_path / "feature_encoder.pkl"
    encoder_data = {
        "feature_names": feature_summary["feature_names"],
        "num_features": feature_summary["num_features"],
    }
    with open(encoder_file, "wb") as f:
        pickle.dump(encoder_data, f)
    print(f"Feature encoder saved to {encoder_file}")

    # Save training metadata
    metadata = {
        "model_type": "GaussianNB",
        "model_version": "1.0",
        "trained_at": datetime.now().isoformat(),
        "validation_results": validation_results,
        "feature_summary": {
            "num_features": feature_summary["num_features"],
            "feature_names": feature_summary["feature_names"],
            "class_distribution": feature_summary["class_distribution"],
        },
    }

    metadata_file = model_path / "training_metadata.json"
    with open(metadata_file, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    print(f"Training metadata saved to {metadata_file}")


def main() -> None:
    """Main entry point for model training."""
    args = parse_args()

    print("=" * 60)
    print("Prescription Violation Bayesian Classifier - Training")
    print("=" * 60)
    print(f"Data directory: {args.data_dir}")
    print(f"Model directory: {args.model_dir}")
    print(f"Test split: {args.test_split}")
    print(f"Feature scaling: {'Disabled' if args.no_scaling else 'Enabled'}")
    print(f"Random seed: {args.random_seed}")
    print()

    try:
        # Load data
        prescriptions, violation_labels = load_data(args.data_dir)

        # Extract features
        X, y, feature_summary = feature_extraction_pipeline(
            prescriptions, violation_labels
        )

        # Split data
        X_train, X_test, y_train, y_test = split_data(
            X, y, args.test_split, args.random_seed
        )

        # Train and validate
        classifier = NaiveBayesClassifier()

        # Apply scaling if not disabled
        use_scaling = not args.no_scaling

        # For array training, we need to handle scaling separately
        import numpy as np

        if use_scaling:
            from sklearn.preprocessing import StandardScaler
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
        else:
            scaler = None
            X_train_scaled = X_train
            X_test_scaled = X_test

        # Train using array interface
        classifier.model.fit(X_train_scaled, y_train)
        classifier.scaler = scaler
        classifier.is_trained = True

        # Validate
        validation_results = {
            "accuracy": float(np.mean(classifier.model.predict(X_test_scaled) == y_test)),
            "train_samples": len(y_train),
            "test_samples": len(y_test),
        }

        # Calculate per-class metrics
        y_pred = classifier.model.predict(X_test_scaled)
        y_proba = classifier.model.predict_proba(X_test_scaled)

        for class_idx, class_name in [(0, "normal"), (1, "violation")]:
            class_mask = y_test == class_idx
            if class_mask.sum() > 0:
                tp = int(np.sum((y_pred == class_idx) & class_mask))
                pp = int(np.sum(y_pred == class_idx))
                ap = int(np.sum(class_mask))

                precision = tp / pp if pp > 0 else 0.0
                recall = tp / ap if ap > 0 else 0.0
                f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

                validation_results[f"{class_name}_precision"] = precision
                validation_results[f"{class_name}_recall"] = recall
                validation_results[f"{class_name}_f1"] = f1

        # AUC
        try:
            from sklearn.metrics import roc_auc_score
            if len(np.unique(y_test)) > 1:
                validation_results["auc"] = float(roc_auc_score(y_test, y_proba[:, 1]))
            else:
                validation_results["auc"] = None
        except Exception:
            validation_results["auc"] = None

        print(f"\nTest Set Results:")
        print(f"  Accuracy:  {validation_results['accuracy']:.4f}")
        print(f"  AUC:       {validation_results.get('auc', 'N/A')}")
        print(f"  Violation Precision: {validation_results.get('violation_precision', 0):.4f}")
        print(f"  Violation Recall:    {validation_results.get('violation_recall', 0):.4f}")
        print(f"  Violation F1:        {validation_results.get('violation_f1', 0):.4f}")

        # Save model
        save_model(classifier, args.model_dir, validation_results, feature_summary)

        print("\n" + "=" * 60)
        print("Training complete!")
        print("=" * 60)

    except FileNotFoundError as e:
        print(f"\nError: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"\nTraining failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()