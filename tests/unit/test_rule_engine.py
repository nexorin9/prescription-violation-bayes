"""Unit tests for Rule Engine module."""

import pytest
import sys
import os
from pathlib import Path

# Add project root to path (same pattern as integration tests)
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

from src.engine.rule_engine import RuleEngine, RuleViolation, RuleCheckResult
from src.data.prescription_parser import Prescription, PrescriptionDrug


class TestRuleEngine:
    """Test cases for RuleEngine."""

    @pytest.fixture
    def rule_engine(self):
        """Create rule engine with default config."""
        return RuleEngine()

    @pytest.fixture
    def sample_prescription(self):
        """Create a sample prescription for testing."""
        return Prescription(
            prescription_id="RX001",
            patient_id="P001",
            patient_age=55,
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

    def test_rule_engine_initialization(self, rule_engine):
        """Test rule engine initializes correctly."""
        assert rule_engine is not None
        assert rule_engine.config_loader is not None

    def test_check_drug_interaction_returns_list(self, rule_engine, sample_prescription):
        """Test that check_drug_interaction returns a list."""
        violations = rule_engine.check_drug_interaction(sample_prescription)
        assert isinstance(violations, list)

    def test_check_dosage_limit_returns_list(self, rule_engine, sample_prescription):
        """Test that check_dosage_limit returns a list."""
        violations = rule_engine.check_dosage_limit(sample_prescription)
        assert isinstance(violations, list)

    def test_check_route_contraindication_returns_list(self, rule_engine, sample_prescription):
        """Test that check_route_contraindication returns a list."""
        violations = rule_engine.check_route_contraindication(sample_prescription)
        assert isinstance(violations, list)

    def test_check_diagnosis_drug_contraindication_returns_list(self, rule_engine, sample_prescription):
        """Test that check_diagnosis_drug_contraindication returns a list."""
        violations = rule_engine.check_diagnosis_drug_contraindication(sample_prescription)
        assert isinstance(violations, list)

    def test_check_time_window_returns_list(self, rule_engine, sample_prescription):
        """Test that check_time_window returns a list."""
        violations = rule_engine.check_time_window(sample_prescription)
        assert isinstance(violations, list)

    def test_check_all_returns_rule_check_result(self, rule_engine, sample_prescription):
        """Test that check_all returns a RuleCheckResult."""
        result = rule_engine.check_all(sample_prescription)
        assert isinstance(result, RuleCheckResult)
        assert result.prescription_id == sample_prescription.prescription_id

    def test_check_all_accumulates_violations(self, rule_engine):
        """Test that check_all accumulates violations from all checks."""
        # Prescription with potential issues
        prescription = Prescription(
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
                    dosage=100.0,
                    unit="IU",
                    route="静推",  # IV push - might be contraindicated
                    frequency="QD",
                )
            ],
        )

        result = rule_engine.check_all(prescription)
        assert isinstance(result.violations, list)

    def test_get_rule_summary(self, rule_engine):
        """Test get_rule_summary returns counts."""
        summary = rule_engine.get_rule_summary()
        assert isinstance(summary, dict)
        assert "drug_interactions" in summary
        assert "dosage_limits" in summary
        assert "route_contraindications" in summary
        assert "diagnosis_drug_contraindications" in summary
        assert "time_window_rules" in summary


class TestRuleViolation:
    """Test cases for RuleViolation dataclass."""

    def test_rule_violation_creation(self):
        """Test creating a RuleViolation."""
        violation = RuleViolation(
            rule_id="TEST_001",
            rule_type="dosage_limit",
            severity="high",
            description="Dosage exceeds maximum",
            drug_codes=["C09AA"],
            drug_names=["依那普利"],
            actual_value="100mg",
            expected_value="不超过50mg",
            recommendation="Reduce dosage",
        )

        assert violation.rule_id == "TEST_001"
        assert violation.rule_type == "dosage_limit"
        assert violation.severity == "high"
        assert len(violation.drug_codes) == 1

    def test_rule_violation_attributes(self):
        """Test RuleViolation attributes."""
        violation = RuleViolation(
            rule_id="TEST_001",
            rule_type="dosage_limit",
            severity="high",
            description="Dosage exceeds maximum",
            drug_codes=["C09AA"],
            drug_names=["依那普利"],
            actual_value="100mg",
            expected_value="不超过50mg",
            recommendation="Reduce dosage",
        )

        # Verify attributes directly (RuleViolation is a dataclass without to_dict)
        assert violation.rule_id == "TEST_001"
        assert violation.rule_type == "dosage_limit"
        assert violation.severity == "high"
        assert violation.drug_codes == ["C09AA"]
        assert violation.drug_names == ["依那普利"]
        assert violation.actual_value == "100mg"
        assert violation.expected_value == "不超过50mg"


class TestRuleCheckResult:
    """Test cases for RuleCheckResult dataclass."""

    def test_rule_check_result_creation(self):
        """Test creating a RuleCheckResult."""
        result = RuleCheckResult(prescription_id="RX001")
        assert result.prescription_id == "RX001"
        assert result.violations == []

    def test_has_violations_false_when_empty(self):
        """Test has_violations returns False when no violations."""
        result = RuleCheckResult(prescription_id="RX001")
        assert result.has_violations() is False

    def test_has_violations_true_when_violations_exist(self):
        """Test has_violations returns True when violations exist."""
        result = RuleCheckResult(prescription_id="RX001")
        result.violations.append(
            RuleViolation(
                rule_id="TEST_001",
                rule_type="dosage_limit",
                severity="high",
                description="Test",
            )
        )
        assert result.has_violations() is True

    def test_get_critical_count(self):
        """Test get_critical_count method."""
        result = RuleCheckResult(prescription_id="RX001")
        result.violations.append(
            RuleViolation(
                rule_id="TEST_001",
                rule_type="dosage_limit",
                severity="critical",
                description="Critical violation",
            )
        )
        result.violations.append(
            RuleViolation(
                rule_id="TEST_002",
                rule_type="drug_interaction",
                severity="high",
                description="High violation",
            )
        )
        assert result.get_critical_count() == 1
        assert result.get_high_count() == 1

    def test_to_dict(self):
        """Test RuleCheckResult to_dict method."""
        result = RuleCheckResult(prescription_id="RX001")
        result.violations.append(
            RuleViolation(
                rule_id="TEST_001",
                rule_type="dosage_limit",
                severity="high",
                description="Test violation",
                drug_codes=["C09AA"],
                drug_names=["依那普利"],
            )
        )

        result_dict = result.to_dict()
        assert isinstance(result_dict, dict)
        assert result_dict["prescription_id"] == "RX001"
        assert result_dict["has_violations"] is True
        assert result_dict["total_violations"] == 1
        assert len(result_dict["violations"]) == 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])