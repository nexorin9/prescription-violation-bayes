"""Bayesian classifier for prescription violation prediction.

Trains a Naive Bayes classifier on historical prescription data to predict
the probability of medical insurance rule violations.
"""

import os
import json
import pickle
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

import numpy as np
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler

from ..data.prescription_parser import Prescription, PrescriptionParser
from ..features.prescription_features import (
    PrescriptionFeatureExtractor,
    encode_prescription,
)


class NaiveBayesClassifier:
    """Naive Bayes classifier for prescription violation prediction.

    Trains on historical prescription features and violation labels to predict
    violation probability for new prescriptions.

    Attributes:
        model: The underlying sklearn GaussianNB model
        scaler: StandardScaler for feature normalization
        feature_extractor: PrescriptionFeatureExtractor instance
        is_trained: Whether the model has been trained
        classes: Class labels (0=normal, 1=violation)
    """

    def __init__(self, config_dir: str = "config"):
        """Initialize the classifier.

        Args:
            config_dir: Path to config directory for feature extractor
        """
        self.model = GaussianNB()
        self.scaler = StandardScaler()
        self.feature_extractor = PrescriptionFeatureExtractor(config_dir)
        self.is_trained = False
        self.classes = np.array([0, 1])  # 0=normal, 1=violation
        self._model_version = "1.0"
        self._feature_count = 24

    def train(
        self,
        prescriptions: List[Prescription],
        violation_labels: Dict[str, bool],
        use_scaling: bool = True,
    ) -> Dict[str, Any]:
        """Train the classifier on prescription data.

        Args:
            prescriptions: List of parsed Prescription objects
            violation_labels: Dict mapping prescription_id -> has_violation (bool)
            use_scaling: Whether to apply standard scaling to features

        Returns:
            Training summary dict with sample counts and class distribution
        """
        if not prescriptions:
            raise ValueError("Empty prescription list provided for training")

        # Extract feature vectors
        X_list = []
        y_list = []

        for prescription in prescriptions:
            prescription_id = prescription.prescription_id
            if prescription_id not in violation_labels:
                continue  # Skip prescriptions without labels

            features = encode_prescription(prescription)
            X_list.append(features)
            y_list.append(1 if violation_labels[prescription_id] else 0)

        if not X_list:
            raise ValueError("No valid prescription-label pairs found")

        X = np.array(X_list, dtype=np.float64)
        y = np.array(y_list)

        # Apply scaling if requested
        if use_scaling:
            X = self.scaler.fit_transform(X)
        else:
            self.scaler = None

        # Train the model
        self.model.fit(X, y)
        self.is_trained = True

        # Compute training accuracy as a simple metric
        y_pred = self.model.predict(X)
        train_accuracy = float(np.mean(y_pred == y))

        # Class distribution
        class_counts = {
            "normal": int(np.sum(y == 0)),
            "violation": int(np.sum(y == 1)),
        }

        summary = {
            "total_samples": len(y),
            "class_counts": class_counts,
            "train_accuracy": round(train_accuracy, 4),
            "feature_count": X.shape[1],
            "use_scaling": use_scaling,
        }

        return summary

    def predict(self, prescription: Prescription) -> int:
        """Predict violation label for a single prescription.

        Args:
            prescription: Parsed Prescription object

        Returns:
            0 for normal, 1 for violation
        """
        if not self.is_trained:
            raise RuntimeError("Model has not been trained yet")

        features = encode_prescription(prescription)
        X = np.array([features], dtype=np.float64)

        if self.scaler is not None:
            X = self.scaler.transform(X)

        return int(self.model.predict(X)[0])

    def predict_proba(self, prescription: Prescription) -> Dict[str, float]:
        """Predict violation probability for a single prescription.

        Args:
            prescription: Parsed Prescription object

        Returns:
            Dict with 'normal_prob' and 'violation_prob' (sum to 1.0)
        """
        if not self.is_trained:
            raise RuntimeError("Model has not been trained yet")

        features = encode_prescription(prescription)
        X = np.array([features], dtype=np.float64)

        if self.scaler is not None:
            X = self.scaler.transform(X)

        proba = self.model.predict_proba(X)[0]

        return {
            "normal_prob": float(proba[0]),
            "violation_prob": float(proba[1]),
        }

    def predict_batch(
        self, prescriptions: List[Prescription]
    ) -> List[Dict[str, Any]]:
        """Predict violation labels and probabilities for multiple prescriptions.

        Args:
            prescriptions: List of parsed Prescription objects

        Returns:
            List of dicts, each containing prescription_id, prediction, and probabilities
        """
        if not self.is_trained:
            raise RuntimeError("Model has not been trained yet")

        results = []
        for prescription in prescriptions:
            proba = self.predict_proba(prescription)
            results.append({
                "prescription_id": prescription.prescription_id,
                "prediction": 1 if proba["violation_prob"] >= 0.5 else 0,
                "violation_probability": proba["violation_prob"],
                "normal_probability": proba["normal_prob"],
            })

        return results

    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the trained model.

        Returns:
            Dict with model metadata
        """
        return {
            "model_type": "GaussianNB",
            "is_trained": self.is_trained,
            "version": self._model_version,
            "feature_count": self._feature_count,
            "has_scaler": self.scaler is not None,
            "classes": self.classes.tolist(),
        }

    def save(self, model_path: str, scaler_path: Optional[str] = None) -> None:
        """Save the trained model and scaler to disk.

        Args:
            model_path: Path to save the model (.pkl)
            scaler_path: Optional path to save the scaler separately
        """
        if not self.is_trained:
            raise RuntimeError("Cannot save an untrained model")

        # Save model
        with open(model_path, "wb") as f:
            pickle.dump(self.model, f)

        # Save scaler
        if scaler_path:
            with open(scaler_path, "wb") as f:
                pickle.dump(self.scaler, f)
        elif self.scaler is not None:
            base = Path(model_path).with_suffix("")
            scaler_path = str(base) + "_scaler.pkl"
            with open(scaler_path, "wb") as f:
                pickle.dump(self.scaler, f)

    def load(self, model_path: str, scaler_path: Optional[str] = None) -> None:
        """Load a trained model and scaler from disk.

        Args:
            model_path: Path to the model file (.pkl)
            scaler_path: Optional path to the scaler file
        """
        # Load model
        with open(model_path, "rb") as f:
            self.model = pickle.load(f)

        # Load scaler if exists
        if scaler_path:
            with open(scaler_path, "rb") as f:
                self.scaler = pickle.load(f)
        else:
            base = Path(model_path).with_suffix("")
            default_scaler = base.parent / (base.stem + "_scaler.pkl")
            if default_scaler.exists():
                with open(str(default_scaler), "rb") as f:
                    self.scaler = pickle.load(f)

        self.is_trained = True


def load_training_data(
    prescriptions_path: str,
    violations_path: str,
) -> Tuple[List[Prescription], Dict[str, bool]]:
    """Load prescription data and violation labels for training.

    Args:
        prescriptions_path: Path to prescriptions CSV/JSON
        violations_path: Path to rule_violations.json

    Returns:
        Tuple of (prescriptions list, violation labels dict)
    """
    # Load prescriptions
    parser = PrescriptionParser()
    prescriptions = parser.parse_file(prescriptions_path)

    # Load violation labels
    with open(violations_path, "r", encoding="utf-8") as f:
        violations_data = json.load(f)

    violation_labels = {}
    for prescription_id, info in violations_data.items():
        violation_labels[prescription_id] = info.get("has_violation", False)

    return prescriptions, violation_labels


# Example usage when run as script
if __name__ == "__main__":
    import sys

    # Default paths for standalone testing
    data_dir = Path(__file__).parent.parent.parent / "data"
    model_dir = Path(__file__).parent.parent.parent / "model"
    model_dir.mkdir(exist_ok=True)

    prescriptions_path = data_dir / "prescriptions.csv"
    violations_path = data_dir / "rule_violations.json"

    if not prescriptions_path.exists() or not violations_path.exists():
        print("Error: Training data not found. Run generate_mock_data.py first.")
        sys.exit(1)

    print("Loading training data...")
    prescriptions, violation_labels = load_training_data(
        str(prescriptions_path), str(violations_path)
    )
    print(f"Loaded {len(prescriptions)} prescriptions")

    print("Training classifier...")
    clf = NaiveBayesClassifier()
    summary = clf.train(prescriptions, violation_labels, use_scaling=True)
    print(f"Training complete: {summary}")

    # Save model
    model_path = model_dir / "prescription_model.pkl"
    clf.save(str(model_path))
    print(f"Model saved to {model_path}")

    # Test prediction
    if prescriptions:
        test_rx = prescriptions[0]
        proba = clf.predict_proba(test_rx)
        print(f"Test prediction for {test_rx.prescription_id}: {proba}")
