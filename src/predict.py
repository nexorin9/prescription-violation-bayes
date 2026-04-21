"""Main prediction interface for prescription violation analysis.

This module provides the unified PrescriptionPredictor class that:
1. Predicts violation probability using Bayesian classifier
2. Checks against rule engine for explicit violations
3. Generates counterfactual reasoning for minimal modifications
4. Produces compliance advice

Workflow:
    Input prescription -> Bayesian probability -> Rule engine check ->
    Counterfactual reasoning -> Compliance advice output
"""

import json
import pickle
import sys
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field

# Handle imports for both package and standalone usage
if __name__ == "__main__" or __name__.startswith("src."):
    # Relative imports when used as package
    try:
        from .data.prescription_parser import Prescription, PrescriptionParser
        from .models.bayesian_classifier import NaiveBayesClassifier
        from .engine.rule_engine import RuleEngine
        from .engine.violation import Violation, ViolationSet
        from .engine.counterfactual_engine import CounterfactualEngine
        from .engine.compliance_advisor import ComplianceAdvisor, ComplianceReport
    except ImportError:
        # Fallback for when run from src directory
        from data.prescription_parser import Prescription, PrescriptionParser
        from models.bayesian_classifier import NaiveBayesClassifier
        from engine.rule_engine import RuleEngine
        from engine.violation import Violation, ViolationSet
        from engine.counterfactual_engine import CounterfactualEngine
        from engine.compliance_advisor import ComplianceAdvisor, ComplianceReport
else:
    # Absolute imports when imported as package
    from src.data.prescription_parser import Prescription, PrescriptionParser
    from src.models.bayesian_classifier import NaiveBayesClassifier
    from src.engine.rule_engine import RuleEngine
    from src.engine.violation import Violation, ViolationSet
    from src.engine.counterfactual_engine import CounterfactualEngine
    from src.engine.compliance_advisor import ComplianceAdvisor, ComplianceReport


@dataclass
class PredictionResult:
    """Result of a single prescription prediction.

    Attributes:
        prescription_id: ID of the prescription
        violation_probability: Predicted probability of violation (0-1)
        rule_violations: List of detected rule violations
        has_violations: Whether any violations were found
        compliance_report: Generated compliance advice
        is_high_risk: Whether the prescription is high risk (prob > 0.5 or has critical violations)
    """
    prescription_id: str
    violation_probability: float
    normal_probability: float
    rule_violations: List[Violation] = field(default_factory=list)
    has_violations: bool = False
    compliance_report: Optional[ComplianceReport] = None
    is_high_risk: bool = False
    prediction_timestamp: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """Convert prediction result to dictionary."""
        return {
            'prescription_id': self.prescription_id,
            'violation_probability': self.violation_probability,
            'normal_probability': self.normal_probability,
            'has_violations': self.has_violations,
            'is_high_risk': self.is_high_risk,
            'prediction_timestamp': self.prediction_timestamp,
            'rule_violations': [v.to_dict() for v in self.rule_violations],
            'compliance_report': self.compliance_report.to_dict() if self.compliance_report else None,
        }

    def to_json(self) -> str:
        """Convert prediction result to JSON string."""
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)

    def get_violation_summary(self) -> Dict[str, int]:
        """Get summary counts of violations by severity."""
        counts = {'critical': 0, 'high': 0, 'medium': 0, 'low': 0}
        for v in self.rule_violations:
            sev = v.severity.lower()
            if sev in counts:
                counts[sev] += 1
        return counts


@dataclass
class BatchPredictionResult:
    """Results of batch prescription prediction.

    Attributes:
        total_count: Total number of prescriptions processed
        high_risk_count: Number of high-risk prescriptions
        violation_count: Number with rule violations
        results: List of individual PredictionResults
        summary: Summary statistics
    """
    total_count: int = 0
    high_risk_count: int = 0
    violation_count: int = 0
    results: List[PredictionResult] = field(default_factory=list)
    summary: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert batch result to dictionary."""
        return {
            'total_count': self.total_count,
            'high_risk_count': self.high_risk_count,
            'violation_count': self.violation_count,
            'high_risk_rate': self.high_risk_count / self.total_count if self.total_count > 0 else 0,
            'violation_rate': self.violation_count / self.total_count if self.total_count > 0 else 0,
            'summary': self.summary,
            'results': [r.to_dict() for r in self.results],
        }

    def to_json(self) -> str:
        """Convert batch result to JSON string."""
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)


class PrescriptionPredictor:
    """Main prediction interface for prescription violation analysis.

    This class orchestrates the complete prediction workflow:
    1. Load/prepare Bayesian model and rule engine
    2. For each prescription:
        a. Predict violation probability (Bayesian)
        b. Check rules (Rule Engine)
        c. Generate compliance advice (Counterfactual + Advisor)
    3. Return structured results

    Usage:
        predictor = PrescriptionPredictor()
        result = predictor.predict_and_advise(prescription)
        print(result.violation_probability)
        print(result.compliance_report.summary)
    """

    def __init__(
        self,
        model_path: str = "model/prescription_model.pkl",
        scaler_path: str = "model/prescription_model_scaler.pkl",
        config_dir: str = "config",
        data_dir: str = "data",
    ):
        """Initialize the predictor.

        Args:
            model_path: Path to the trained Bayesian model (.pkl)
            scaler_path: Path to the feature scaler (.pkl)
            config_dir: Path to configuration directory
            data_dir: Path to data directory
        """
        self.config_dir = Path(config_dir)
        self.data_dir = Path(data_dir)
        self.model_path = Path(model_path)
        self.scaler_path = Path(scaler_path)

        # Initialize components
        self.classifier: Optional[NaiveBayesClassifier] = None
        self.rule_engine: Optional[RuleEngine] = None
        self.counterfactual_engine: Optional[CounterfactualEngine] = None
        self.compliance_advisor: Optional[ComplianceAdvisor] = None
        self.prescription_parser = PrescriptionParser()

        # Model info
        self._model_loaded = False
        self._model_info: Dict[str, Any] = {}

    def load_model(self) -> bool:
        """Load the trained Bayesian model from disk.

        Returns:
            True if model loaded successfully, False otherwise.
        """
        try:
            if not self.model_path.exists():
                print(f"Warning: Model file not found at {self.model_path}")
                return False

            self.classifier = NaiveBayesClassifier(self.config_dir)
            self.classifier.load(str(self.model_path), str(self.scaler_path))
            self._model_info = self.classifier.get_model_info()
            self._model_loaded = True
            return True
        except Exception as e:
            print(f"Error loading model: {e}")
            return False

    def load_components(self) -> None:
        """Load all required components (model + rule engine)."""
        # Try to load model (may fail if no trained model yet)
        if not self._model_loaded:
            self.load_model()

        # Always load rule engine (doesn't require training)
        self.rule_engine = RuleEngine(str(self.config_dir))

        # Load counterfactual engine
        self.counterfactual_engine = CounterfactualEngine(str(self.config_dir))

        # Load compliance advisor
        self.compliance_advisor = ComplianceAdvisor(str(self.config_dir))

    @property
    def is_model_loaded(self) -> bool:
        """Check if the model is loaded."""
        return self._model_loaded

    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the loaded model.

        Returns:
            Dictionary with model metadata.
        """
        info = {
            'model_loaded': self._model_loaded,
            'components_ready': {
                'rule_engine': self.rule_engine is not None,
                'counterfactual_engine': self.counterfactual_engine is not None,
                'compliance_advisor': self.compliance_advisor is not None,
            }
        }

        if self._model_loaded:
            info['model'] = self._model_info

        if self.rule_engine:
            info['rule_summary'] = self.rule_engine.get_rule_summary()

        return info

    def predict_violation_probability(self, prescription: Prescription) -> Dict[str, float]:
        """Predict violation probability using Bayesian classifier.

        Args:
            prescription: Parsed Prescription object.

        Returns:
            Dictionary with 'violation_prob' and 'normal_prob'.
        """
        if not self.classifier or not self._model_loaded:
            # Return default probabilities if model not available
            return {
                'violation_prob': 0.5,
                'normal_prob': 0.5,
                'model_available': False,
            }

        proba = self.classifier.predict_proba(prescription)
        return {
            'violation_prob': proba['violation_prob'],
            'normal_prob': proba['normal_prob'],
            'model_available': True,
        }

    def check_rules(self, prescription: Prescription) -> ViolationSet:
        """Check prescription against medical insurance rules.

        Args:
            prescription: Parsed Prescription object.

        Returns:
            ViolationSet containing all detected violations.
        """
        if not self.rule_engine:
            self.rule_engine = RuleEngine(str(self.config_dir))

        result = self.rule_engine.check_all(prescription)

        # Convert to standard ViolationSet
        violation_set = ViolationSet.from_rule_check_result(result)
        return violation_set

    def generate_advice(
        self,
        prescription: Prescription,
        violation_prob: float,
        violations: List[Violation]
    ) -> ComplianceReport:
        """Generate compliance advice for a prescription.

        Args:
            prescription: Parsed Prescription object.
            violation_prob: Predicted violation probability.
            violations: List of detected violations.

        Returns:
            ComplianceReport with advice and recommendations.
        """
        if not self.counterfactual_engine:
            self.counterfactual_engine = CounterfactualEngine(str(self.config_dir))

        if not self.compliance_advisor:
            self.compliance_advisor = ComplianceAdvisor(str(self.config_dir))

        # Generate modification plan
        modification_plan = self.counterfactual_engine.generate_modification_plan(
            prescription, violations
        )

        # Generate compliance report
        report = self.compliance_advisor.generate_summary_report(
            prescription.prescription_id,
            violation_prob,
            violations,
            modification_plan
        )

        return report

    def predict_and_advise(
        self,
        prescription: Prescription,
        skip_advice: bool = False
    ) -> PredictionResult:
        """Complete prediction and advice workflow for a single prescription.

        This is the main entry point for single prescription analysis.

        Args:
            prescription: Parsed Prescription object.
            skip_advice: If True, skip compliance advice generation (faster).

        Returns:
            PredictionResult with probability, violations, and advice.
        """
        # Ensure components are loaded
        if not self.rule_engine:
            self.load_components()

        from datetime import datetime
        timestamp = datetime.now().isoformat()

        # Step 1: Predict violation probability (Bayesian)
        proba_result = self.predict_violation_probability(prescription)
        violation_prob = proba_result['violation_prob']
        normal_prob = proba_result['normal_prob']

        # Step 2: Check rules
        violation_set = self.check_rules(prescription)
        has_violations = violation_set.has_violations()
        violations = list(violation_set.violations)

        # Step 3: Generate compliance advice
        compliance_report = None
        if not skip_advice:
            compliance_report = self.generate_advice(
                prescription, violation_prob, violations
            )

        # Determine high risk
        has_critical = any(v.severity == 'critical' for v in violations)
        is_high_risk = violation_prob > 0.5 or has_critical

        return PredictionResult(
            prescription_id=prescription.prescription_id,
            violation_probability=violation_prob,
            normal_probability=normal_prob,
            rule_violations=violations,
            has_violations=has_violations,
            compliance_report=compliance_report,
            is_high_risk=is_high_risk,
            prediction_timestamp=timestamp,
        )

    def predict_from_dict(self, data: Dict[str, Any]) -> PredictionResult:
        """Predict from a dictionary (convenience method).

        Args:
            data: Dictionary with prescription data.

        Returns:
            PredictionResult.
        """
        prescription = self.prescription_parser.parse_from_dict(data)
        return self.predict_and_advise(prescription)

    def predict_from_file(self, file_path: str) -> List[PredictionResult]:
        """Predict from a file (JSON or CSV).

        Args:
            file_path: Path to prescription data file.

        Returns:
            List of PredictionResults.
        """
        prescriptions = self.prescription_parser.parse_file(file_path)
        return self.batch_predict(prescriptions)

    def batch_predict(
        self,
        prescriptions: List[Prescription],
        skip_advice: bool = False,
        high_risk_only: bool = False
    ) -> BatchPredictionResult:
        """Batch prediction for multiple prescriptions.

        Args:
            prescriptions: List of Prescription objects.
            skip_advice: If True, skip compliance advice generation.
            high_risk_only: If True, only return high-risk results.

        Returns:
            BatchPredictionResult with all predictions and summary.
        """
        results: List[PredictionResult] = []

        for prescription in prescriptions:
            try:
                result = self.predict_and_advise(prescription, skip_advice)
                if high_risk_only and not result.is_high_risk:
                    continue
                results.append(result)
            except Exception as e:
                print(f"Error predicting {prescription.prescription_id}: {e}")
                # Create error result
                results.append(PredictionResult(
                    prescription_id=prescription.prescription_id,
                    violation_probability=-1,
                    normal_probability=-1,
                    prediction_timestamp="",
                ))

        # Compute summary statistics
        total = len(results)
        high_risk = sum(1 for r in results if r.is_high_risk)
        violations = sum(1 for r in results if r.has_violations)

        # Probability statistics
        probs = [r.violation_probability for r in results if r.violation_probability >= 0]
        avg_prob = sum(probs) / len(probs) if probs else 0

        summary = {
            'avg_violation_probability': round(avg_prob, 4),
            'high_risk_rate': round(high_risk / total, 4) if total > 0 else 0,
            'violation_rate': round(violations / total, 4) if total > 0 else 0,
        }

        return BatchPredictionResult(
            total_count=total,
            high_risk_count=high_risk,
            violation_count=violations,
            results=results,
            summary=summary,
        )

    def predict_and_advise_json(
        self,
        prescription_data: Dict[str, Any],
        as_json: bool = True
    ) -> str:
        """Predict and return result as JSON string.

        Args:
            prescription_data: Dictionary with prescription data.
            as_json: If True, return JSON string.

        Returns:
            PredictionResult as dict or JSON string.
        """
        result = self.predict_from_dict(prescription_data)
        if as_json:
            return result.to_json()
        return result  # type: ignore

    def batch_predict_json(
        self,
        file_path: str,
        as_json: bool = True
    ) -> str:
        """Batch predict from file and return results as JSON.

        Args:
            file_path: Path to prescription data file.
            as_json: If True, return JSON string.

        Returns:
            BatchPredictionResult as dict or JSON string.
        """
        results = self.predict_from_file(file_path)
        batch_result = BatchPredictionResult(
            total_count=len(results),
            results=results,
        )

        if as_json:
            return batch_result.to_json()
        return batch_result  # type: ignore


# =============================================================================
# Convenience functions for direct usage
# =============================================================================

def predict_prescription(
    prescription_data: Dict[str, Any],
    model_path: str = "model/prescription_model.pkl",
    config_dir: str = "config"
) -> Dict[str, Any]:
    """Convenience function for single prescription prediction.

    Args:
        prescription_data: Dictionary with prescription data.
        model_path: Path to trained model.
        config_dir: Path to config directory.

    Returns:
        Prediction result as dictionary.
    """
    predictor = PrescriptionPredictor(model_path=model_path, config_dir=config_dir)
    predictor.load_components()
    result = predictor.predict_from_dict(prescription_data)
    return result.to_dict()


def batch_predict_prescriptions(
    file_path: str,
    model_path: str = "model/prescription_model.pkl",
    config_dir: str = "config"
) -> Dict[str, Any]:
    """Convenience function for batch prescription prediction.

    Args:
        file_path: Path to prescription data file (JSON/CSV).
        model_path: Path to trained model.
        config_dir: Path to config directory.

    Returns:
        Batch prediction result as dictionary.
    """
    predictor = PrescriptionPredictor(model_path=model_path, config_dir=config_dir)
    predictor.load_components()
    batch_result = predictor.predict_from_file(file_path)
    return batch_result.to_dict()


# =============================================================================
# Main entry point for CLI usage
# =============================================================================

if __name__ == "__main__":
    import sys

    # Example usage
    print("Prescription Violation Predictor - Standalone Mode")
    print("=" * 50)

    # Create predictor
    predictor = PrescriptionPredictor()

    # Check model status
    model_info = predictor.get_model_info()
    print(f"Model loaded: {model_info['model_loaded']}")

    if model_info.get('rule_summary'):
        print(f"Rules loaded: {model_info['rule_summary']}")

    # Example prescription for testing
    example_prescription = {
        "prescription_id": "RX_001",
        "patient_id": "P001",
        "patient_age": 65,
        "patient_gender": "M",
        "patient_type": "outpatient",
        "diagnosis_codes": ["I10", "E11"],
        "diagnosis_names": ["原发性高血压", "2型糖尿病"],
        "prescription_date": "2026-04-21",
        "doctor_id": "D001",
        "department": "内分泌科",
        "drugs": [
            {
                "drug_code": "C09AA",
                "drug_name": "卡托普利",
                "dosage": 50,
                "unit": "mg",
                "route": "口服",
                "frequency": "TID"
            },
            {
                "drug_code": "A10A",
                "drug_name": "胰岛素",
                "dosage": 30,
                "unit": "IU",
                "route": "皮下",
                "frequency": "BID"
            }
        ]
    }

    print("\nProcessing example prescription...")
    result = predictor.predict_and_advise(example_prescription)

    print(f"\nPrescription ID: {result.prescription_id}")
    print(f"Violation Probability: {result.violation_probability:.1%}")
    print(f"Has Violations: {result.has_violations}")
    print(f"Is High Risk: {result.is_high_risk}")

    if result.compliance_report:
        print(f"\nCompliance Summary: {result.compliance_report.summary}")
