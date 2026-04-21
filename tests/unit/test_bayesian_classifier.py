"""Unit tests for Bayesian classifier module."""

import pytest
import sys
import os
from pathlib import Path

# Add project root to path (same pattern as integration tests)
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

from src.models.bayesian_classifier import (
    NaiveBayesClassifier,
    load_training_data,
)
from src.data.prescription_parser import Prescription, PrescriptionDrug, PrescriptionParser
from src.features.prescription_features import encode_prescription


class TestNaiveBayesClassifier:
    """Test cases for NaiveBayesClassifier."""

    @pytest.fixture
    def sample_prescriptions(self):
        """Create sample prescriptions for testing."""
        return [
            Prescription(
                prescription_id="RX001",
                patient_id="P001",
                patient_age=45,
                patient_gender="M",
                patient_type="outpatient",
                diagnosis_codes=["I10"],
                diagnosis_names=["高血压"],
                prescription_date="2024-01-15",
                doctor_id="D001",
                department="心内科",
                drugs=[
                    PrescriptionDrug(
                        drug_code="C09AA",
                        drug_name="依那普利",
                        dosage=10.0,
                        unit="mg",
                        route="口服",
                        frequency="QD",
                    )
                ],
            ),
            Prescription(
                prescription_id="RX002",
                patient_id="P002",
                patient_age=65,
                patient_gender="F",
                patient_type="inpatient",
                diagnosis_codes=["E11"],
                diagnosis_names=["2型糖尿病"],
                prescription_date="2024-01-15",
                doctor_id="D002",
                department="内分泌科",
                drugs=[
                    PrescriptionDrug(
                        drug_code="A10A",
                        drug_name="胰岛素",
                        dosage=20.0,
                        unit="IU",
                        route="皮下",
                        frequency="BID",
                    )
                ],
            ),
            Prescription(
                prescription_id="RX003",
                patient_id="P003",
                patient_age=35,
                patient_gender="M",
                patient_type="outpatient",
                diagnosis_codes=["J06"],
                diagnosis_names=["上呼吸道感染"],
                prescription_date="2024-01-15",
                doctor_id="D003",
                department="呼吸科",
                drugs=[
                    PrescriptionDrug(
                        drug_code="J01FA",
                        drug_name="阿奇霉素",
                        dosage=250.0,
                        unit="mg",
                        route="口服",
                        frequency="QD",
                    )
                ],
            ),
        ]

    @pytest.fixture
    def violation_labels(self):
        """Create violation labels for testing."""
        return {
            "RX001": True,   # violation
            "RX002": False,  # normal
            "RX003": False,  # normal
        }

    def test_classifier_initialization(self):
        """Test classifier initializes with correct defaults."""
        clf = NaiveBayesClassifier()
        assert clf.model is not None
        assert clf.scaler is not None
        assert clf.is_trained is False
        assert len(clf.classes) == 2

    def test_train_with_empty_prescriptions_raises_error(self):
        """Test that training with empty list raises ValueError."""
        clf = NaiveBayesClassifier()
        with pytest.raises(ValueError, match="Empty prescription list"):
            clf.train([], {})

    def test_train_with_no_matching_labels(self):
        """Test training with prescriptions that have no labels."""
        clf = NaiveBayesClassifier()
        prescriptions = [
            Prescription(
                prescription_id="RX001",
                patient_id="P001",
                patient_age=45,
                patient_gender="M",
                patient_type="outpatient",
                diagnosis_codes=["I10"],
                diagnosis_names=["高血压"],
                prescription_date="2024-01-15",
                doctor_id="D001",
                department="心内科",
                drugs=[
                    PrescriptionDrug(
                        drug_code="C09AA",
                        drug_name="依那普利",
                        dosage=10.0,
                        unit="mg",
                        route="口服",
                        frequency="QD",
                    )
                ],
            )
        ]
        with pytest.raises(ValueError, match="No valid prescription-label pairs"):
            clf.train(prescriptions, {})

    def test_train_produces_summary(self, sample_prescriptions, violation_labels):
        """Test that training produces a summary dict."""
        clf = NaiveBayesClassifier()
        summary = clf.train(sample_prescriptions, violation_labels)

        assert "total_samples" in summary
        assert "class_counts" in summary
        assert "train_accuracy" in summary
        assert summary["total_samples"] == 3
        assert summary["class_counts"]["violation"] == 1
        assert summary["class_counts"]["normal"] == 2

    def test_train_sets_is_trained_flag(self, sample_prescriptions, violation_labels):
        """Test that training sets the is_trained flag."""
        clf = NaiveBayesClassifier()
        assert clf.is_trained is False
        clf.train(sample_prescriptions, violation_labels)
        assert clf.is_trained is True

    def test_predict_raises_error_when_not_trained(self, sample_prescriptions):
        """Test that predict raises RuntimeError when model not trained."""
        clf = NaiveBayesClassifier()
        with pytest.raises(RuntimeError, match="not been trained"):
            clf.predict(sample_prescriptions[0])

    def test_predict_returns_int(self, sample_prescriptions, violation_labels):
        """Test that predict returns an integer (0 or 1)."""
        clf = NaiveBayesClassifier()
        clf.train(sample_prescriptions, violation_labels)

        prediction = clf.predict(sample_prescriptions[0])
        assert isinstance(prediction, int)
        assert prediction in [0, 1]

    def test_predict_proba_returns_probabilities(
        self, sample_prescriptions, violation_labels
    ):
        """Test that predict_proba returns valid probabilities."""
        clf = NaiveBayesClassifier()
        clf.train(sample_prescriptions, violation_labels)

        proba = clf.predict_proba(sample_prescriptions[0])
        assert "normal_prob" in proba
        assert "violation_prob" in proba
        assert 0.0 <= proba["normal_prob"] <= 1.0
        assert 0.0 <= proba["violation_prob"] <= 1.0
        # Probabilities should sum to 1
        assert abs(proba["normal_prob"] + proba["violation_prob"] - 1.0) < 1e-6

    def test_predict_batch_returns_list(self, sample_prescriptions, violation_labels):
        """Test that predict_batch returns a list of results."""
        clf = NaiveBayesClassifier()
        clf.train(sample_prescriptions, violation_labels)

        results = clf.predict_batch(sample_prescriptions)
        assert isinstance(results, list)
        assert len(results) == 3

        for result in results:
            assert "prescription_id" in result
            assert "prediction" in result
            assert "violation_probability" in result
            assert "normal_probability" in result

    def test_get_model_info(self):
        """Test get_model_info returns correct metadata."""
        clf = NaiveBayesClassifier()
        info = clf.get_model_info()

        assert info["model_type"] == "GaussianNB"
        assert "is_trained" in info
        assert "version" in info
        assert "feature_count" in info
        assert "has_scaler" in info
        assert "classes" in info


class TestEncodePrescription:
    """Test cases for encode_prescription function."""

    def test_encode_prescription_returns_list(self):
        """Test that encode_prescription returns a list."""
        prescription = Prescription(
            prescription_id="RX001",
            patient_id="P001",
            patient_age=45,
            patient_gender="M",
            patient_type="outpatient",
            diagnosis_codes=["I10"],
            diagnosis_names=["高血压"],
            prescription_date="2024-01-15",
            doctor_id="D001",
            department="心内科",
            drugs=[
                PrescriptionDrug(
                    drug_code="C09AA",
                    drug_name="依那普利",
                    dosage=10.0,
                    unit="mg",
                    route="口服",
                    frequency="QD",
                )
            ],
        )

        features = encode_prescription(prescription)
        assert isinstance(features, list)
        assert len(features) == 24  # 24-dimensional feature vector

    def test_encode_prescription_all_floats(self):
        """Test that all encoded features are floats."""
        prescription = Prescription(
            prescription_id="RX001",
            patient_id="P001",
            patient_age=45,
            patient_gender="M",
            patient_type="outpatient",
            diagnosis_codes=["I10"],
            diagnosis_names=["高血压"],
            prescription_date="2024-01-15",
            doctor_id="D001",
            department="心内科",
            drugs=[
                PrescriptionDrug(
                    drug_code="C09AA",
                    drug_name="依那普利",
                    dosage=10.0,
                    unit="mg",
                    route="口服",
                    frequency="QD",
                )
            ],
        )

        features = encode_prescription(prescription)
        for f in features:
            assert isinstance(f, float), f"Expected float, got {type(f)}"

    def test_encode_prescription_with_multiple_drugs(self):
        """Test encoding prescription with multiple drugs."""
        prescription = Prescription(
            prescription_id="RX002",
            patient_id="P002",
            patient_age=70,
            patient_gender="F",
            patient_type="inpatient",
            diagnosis_codes=["I10", "E11"],
            diagnosis_names=["高血压", "糖尿病"],
            prescription_date="2024-01-15",
            doctor_id="D002",
            department="老年科",
            drugs=[
                PrescriptionDrug(
                    drug_code="C09AA",
                    drug_name="依那普利",
                    dosage=10.0,
                    unit="mg",
                    route="口服",
                    frequency="QD",
                ),
                PrescriptionDrug(
                    drug_code="A10A",
                    drug_name="胰岛素",
                    dosage=20.0,
                    unit="IU",
                    route="皮下",
                    frequency="BID",
                ),
            ],
        )

        features = encode_prescription(prescription)
        assert len(features) == 24
        # Drug count should be 2
        assert features[5] == 2.0


class TestPrescriptionParser:
    """Test cases for PrescriptionParser."""

    def test_parse_from_dict(self):
        """Test parsing prescription from dictionary."""
        parser = PrescriptionParser()
        data = {
            "prescription_id": "RX001",
            "patient_id": "P001",
            "patient_age": 45,
            "patient_gender": "M",
            "patient_type": "outpatient",
            "diagnosis_codes": ["I10"],
            "diagnosis_names": ["高血压"],
            "prescription_date": "2024-01-15",
            "doctor_id": "D001",
            "department": "心内科",
            "drugs": [
                {
                    "drug_code": "C09AA",
                    "drug_name": "依那普利",
                    "dosage": 10.0,
                    "unit": "mg",
                    "route": "口服",
                    "frequency": "QD",
                }
            ],
        }

        prescription = parser.parse_from_dict(data)
        assert prescription.prescription_id == "RX001"
        assert prescription.patient_age == 45
        assert len(prescription.drugs) == 1
        assert prescription.drugs[0].drug_code == "C09AA"

    def test_to_dict_roundtrip(self):
        """Test that to_dict produces correct output."""
        parser = PrescriptionParser()
        prescription = Prescription(
            prescription_id="RX001",
            patient_id="P001",
            patient_age=45,
            patient_gender="M",
            patient_type="outpatient",
            diagnosis_codes=["I10"],
            diagnosis_names=["高血压"],
            prescription_date="2024-01-15",
            doctor_id="D001",
            department="心内科",
            drugs=[
                PrescriptionDrug(
                    drug_code="C09AA",
                    drug_name="依那普利",
                    dosage=10.0,
                    unit="mg",
                    route="口服",
                    frequency="QD",
                )
            ],
        )

        result = parser.to_dict(prescription)
        assert result["prescription_id"] == "RX001"
        assert result["patient_age"] == 45
        assert len(result["drugs"]) == 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])