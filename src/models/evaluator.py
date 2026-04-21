"""Model evaluator for prescription violation prediction.

Provides evaluation metrics (accuracy, precision, recall, F1, AUC) and
generates evaluation reports for the Bayesian classifier.
"""

import json
import os
import pickle
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime

import numpy as np


class ModelEvaluator:
    """Evaluator for prescription violation Bayesian classifier.

    Provides methods to calculate classification metrics and generate
    evaluation reports.
    """

    def __init__(self, model_path: str, scaler_path: Optional[str] = None):
        """Initialize the evaluator.

        Args:
            model_path: Path to trained model (.pkl)
            scaler_path: Optional path to scaler file
        """
        self.model_path = model_path
        self.scaler_path = scaler_path
        self.model = None
        self.scaler = None
        self._load_model()

    def _load_model(self) -> None:
        """Load the trained model and scaler from disk."""
        with open(self.model_path, "rb") as f:
            self.model = pickle.load(f)

        if self.scaler_path:
            with open(self.scaler_path, "rb") as f:
                self.scaler = pickle.load(f)
        else:
            base = Path(self.model_path).with_suffix("")
            default_scaler = base.parent / (base.stem + "_scaler.pkl")
            if default_scaler.exists():
                with open(str(default_scaler), "rb") as f:
                    self.scaler = pickle.load(f)

    def calc_accuracy(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Calculate accuracy.

        Args:
            y_true: Ground truth labels
            y_pred: Predicted labels

        Returns:
            Accuracy score (0-1)
        """
        return float(np.mean(y_true == y_pred))

    def calc_precision_recall(
        self, y_true: np.ndarray, y_pred: np.ndarray, positive_class: int = 1
    ) -> Dict[str, float]:
        """Calculate precision and recall for a specific class.

        Args:
            y_true: Ground truth labels
            y_pred: Predicted labels
            positive_class: The positive class to evaluate (default: 1 for violation)

        Returns:
            Dict with precision and recall values
        """
        # True positives: correctly predicted as positive
        tp = int(np.sum((y_pred == positive_class) & (y_true == positive_class)))
        # False positives: predicted positive but actually negative
        fp = int(np.sum((y_pred == positive_class) & (y_true != positive_class)))
        # False negatives: predicted negative but actually positive
        fn = int(np.sum((y_pred != positive_class) & (y_true == positive_class)))

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

        return {
            "precision": precision,
            "recall": recall,
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
        }

    def calc_f1_score(self, precision: float, recall: float) -> float:
        """Calculate F1 score from precision and recall.

        Args:
            precision: Precision value
            recall: Recall value

        Returns:
            F1 score
        """
        if precision + recall == 0:
            return 0.0
        return 2 * precision * recall / (precision + recall)

    def calc_auc(
        self, y_true: np.ndarray, y_proba: np.ndarray, positive_class: int = 1
    ) -> Optional[float]:
        """Calculate AUC (Area Under the ROC Curve).

        Args:
            y_true: Ground truth labels
            y_proba: Predicted probabilities for each class
            positive_class: The positive class index

        Returns:
            AUC value or None if cannot be calculated
        """
        if len(np.unique(y_true)) < 2:
            return None  # Cannot compute AUC with only one class

        from sklearn.metrics import roc_auc_score

        try:
            return float(roc_auc_score(y_true, y_proba[:, positive_class]))
        except Exception:
            return None

    def calc_confusion_matrix(
        self, y_true: np.ndarray, y_pred: np.ndarray
    ) -> Dict[str, int]:
        """Calculate confusion matrix.

        Args:
            y_true: Ground truth labels
            y_pred: Predicted labels

        Returns:
            Dict with TN, FP, FN, TP counts
        """
        tn = int(np.sum((y_pred == 0) & (y_true == 0)))
        fp = int(np.sum((y_pred == 1) & (y_true == 0)))
        fn = int(np.sum((y_pred == 0) & (y_true == 1)))
        tp = int(np.sum((y_pred == 1) & (y_true == 1)))

        return {
            "true_negatives": tn,
            "false_positives": fp,
            "false_negatives": fn,
            "true_positives": tp,
        }

    def calc_specificity(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Calculate specificity (true negative rate).

        Args:
            y_true: Ground truth labels
            y_pred: Predicted labels

        Returns:
            Specificity score
        """
        tn = int(np.sum((y_pred == 0) & (y_true == 0)))
        actual_negatives = int(np.sum(y_true == 0))
        return tn / actual_negatives if actual_negatives > 0 else 0.0

    def evaluate(
        self, X: np.ndarray, y_true: np.ndarray
    ) -> Dict[str, Any]:
        """Run full evaluation on test data.

        Args:
            X: Feature matrix
            y_true: Ground truth labels

        Returns:
            Complete evaluation results
        """
        # Scale features if scaler exists
        if self.scaler is not None:
            X = self.scaler.transform(X)

        # Get predictions
        y_pred = self.model.predict(X)
        y_proba = self.model.predict_proba(X)

        # Calculate metrics
        results = {
            "accuracy": self.calc_accuracy(y_true, y_pred),
        }

        # Per-class precision/recall for violation (class 1)
        violation_metrics = self.calc_precision_recall(y_true, y_pred, positive_class=1)
        results["violation_precision"] = violation_metrics["precision"]
        results["violation_recall"] = violation_metrics["recall"]
        results["violation_f1"] = self.calc_f1_score(
            violation_metrics["precision"], violation_metrics["recall"]
        )
        results["violation_tp"] = violation_metrics["true_positives"]
        results["violation_fp"] = violation_metrics["false_positives"]
        results["violation_fn"] = violation_metrics["false_negatives"]

        # Per-class precision/recall for normal (class 0)
        normal_metrics = self.calc_precision_recall(y_true, y_pred, positive_class=0)
        results["normal_precision"] = normal_metrics["precision"]
        results["normal_recall"] = normal_metrics["recall"]
        results["normal_f1"] = self.calc_f1_score(
            normal_metrics["precision"], normal_metrics["recall"]
        )

        # Confusion matrix
        confusion = self.calc_confusion_matrix(y_true, y_pred)
        results.update(confusion)

        # Specificity
        results["specificity"] = self.calc_specificity(y_true, y_pred)

        # AUC
        results["auc"] = self.calc_auc(y_true, y_proba, positive_class=1)

        # Overall F1 (macro average)
        results["macro_f1"] = (results["violation_f1"] + results["normal_f1"]) / 2

        return results

    def generate_evaluation_report(
        self,
        results: Dict[str, Any],
        output_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Generate formatted evaluation report.

        Args:
            results: Evaluation results from evaluate()
            output_path: Optional path to save JSON report

        Returns:
            Formatted evaluation report
        """
        report = {
            "generated_at": datetime.now().isoformat(),
            "model_path": str(self.model_path),
            "metrics": {
                "accuracy": round(results["accuracy"], 4),
                "auc": round(results["auc"], 4) if results["auc"] else None,
                "macro_f1": round(results["macro_f1"], 4),
                "violation_class": {
                    "precision": round(results["violation_precision"], 4),
                    "recall": round(results["violation_recall"], 4),
                    "f1": round(results["violation_f1"], 4),
                },
                "normal_class": {
                    "precision": round(results["normal_precision"], 4),
                    "recall": round(results["normal_recall"], 4),
                    "f1": round(results["normal_f1"], 4),
                },
                "specificity": round(results["specificity"], 4),
            },
            "confusion_matrix": {
                "true_negatives": results["true_negatives"],
                "false_positives": results["false_positives"],
                "false_negatives": results["false_negatives"],
                "true_positives": results["true_positives"],
            },
            "interpretation": self._generate_interpretation(results),
        }

        if output_path:
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2, ensure_ascii=False)

        return report

    def _generate_interpretation(self, results: Dict[str, Any]) -> Dict[str, str]:
        """Generate human-readable interpretation of results.

        Args:
            results: Evaluation results

        Returns:
            Dict of interpretation messages
        """
        interpretation = {}

        # Accuracy interpretation
        acc = results["accuracy"]
        if acc >= 0.9:
            interpretation["accuracy"] = "优秀 - 模型准确率超过90%"
        elif acc >= 0.8:
            interpretation["accuracy"] = "良好 - 模型准确率在80%-90%之间"
        elif acc >= 0.7:
            interpretation["accuracy"] = "一般 - 模型准确率在70%-80%之间，建议优化"
        else:
            interpretation["accuracy"] = "较差 - 模型准确率低于70%，需要重大改进"

        # Violation recall interpretation (most important for medical compliance)
        recall = results["violation_recall"]
        if recall >= 0.9:
            interpretation["violation_recall"] = "优秀 - 能识别90%以上的违规处方"
        elif recall >= 0.8:
            interpretation["violation_recall"] = "良好 - 能识别80%-90%的违规处方"
        elif recall >= 0.7:
            interpretation["violation_recall"] = "一般 - 能识别70%-80%的违规处方，建议提升"
        else:
            interpretation["violation_recall"] = "较差 - 漏识别较多违规处方，需重点优化"

        # AUC interpretation
        auc = results.get("auc")
        if auc is not None:
            if auc >= 0.95:
                interpretation["auc"] = "优秀 - AUC超过0.95，区分能力很强"
            elif auc >= 0.9:
                interpretation["auc"] = "良好 - AUC在0.90-0.95之间"
            elif auc >= 0.8:
                interpretation["auc"] = "一般 - AUC在0.80-0.90之间"
            else:
                interpretation["auc"] = "较差 - AUC低于0.80"

        return interpretation


def run_evaluation(
    data_dir: str = "data",
    model_dir: str = "model",
    output_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Run evaluation on the trained model.

    Args:
        data_dir: Directory containing test data
        model_dir: Directory containing trained model
        output_path: Optional path to save evaluation report JSON

    Returns:
        Evaluation results
    """
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent.parent))

    from src.data.prescription_parser import PrescriptionParser
    from src.features.prescription_features import encode_prescription

    # Load test data
    parser = PrescriptionParser()
    prescriptions = parser.parse_file(os.path.join(data_dir, "prescriptions.csv"))

    with open(os.path.join(data_dir, "rule_violations.json"), "r", encoding="utf-8") as f:
        violations_data = json.load(f)

    # Prepare features and labels
    X_list = []
    y_list = []
    for prescription in prescriptions:
        prescription_id = prescription.prescription_id
        if prescription_id not in violations_data:
            continue
        X_list.append(encode_prescription(prescription))
        y_list.append(1 if violations_data[prescription_id].get("has_violation", False) else 0)

    X = np.array(X_list, dtype=np.float64)
    y = np.array(y_list)

    # Initialize evaluator
    model_path = os.path.join(model_dir, "prescription_model.pkl")
    evaluator = ModelEvaluator(model_path)

    # Run evaluation
    results = evaluator.evaluate(X, y)

    # Generate report
    if output_path is None:
        output_path = os.path.join(data_dir, "evaluation_report.json")

    report = evaluator.generate_evaluation_report(results, output_path)

    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate prescription violation model")
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data",
        help="Directory containing test data",
    )
    parser.add_argument(
        "--model-dir",
        type=str,
        default="model",
        help="Directory containing trained model",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output path for evaluation report JSON",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("Prescription Violation Model - Evaluation")
    print("=" * 60)

    results = run_evaluation(args.data_dir, args.model_dir, args.output)

    print(f"\nEvaluation Results:")
    print(f"  Accuracy:           {results['accuracy']:.4f}")
    print(f"  AUC:                {results.get('auc', 'N/A'):.4f}" if results.get('auc') else "  AUC:                N/A")
    print(f"  Violation Precision: {results['violation_precision']:.4f}")
    print(f"  Violation Recall:     {results['violation_recall']:.4f}")
    print(f"  Violation F1:         {results['violation_f1']:.4f}")
    print(f"  Macro F1:             {results['macro_f1']:.4f}")
    print(f"  Specificity:          {results['specificity']:.4f}")

    print(f"\nConfusion Matrix:")
    print(f"  TN: {results['true_negatives']}, FP: {results['false_positives']}")
    print(f"  FN: {results['false_negatives']}, TP: {results['true_positives']}")

    output_path = args.output or os.path.join(args.data_dir, "evaluation_report.json")
    print(f"\nEvaluation report saved to: {output_path}")