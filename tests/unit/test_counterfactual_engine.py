"""Unit tests for Counterfactual Engine module."""

import pytest
import sys
import os
from pathlib import Path

# Add project root to path (same pattern as integration tests)
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

from src.engine.counterfactual_engine import (
    CounterfactualEngine,
    Modification,
    CandidatePrescription,
)
from src.engine.violation import Violation
from src.data.prescription_parser import Prescription, PrescriptionDrug


class TestCounterfactualEngine:
    """Test cases for CounterfactualEngine."""

    @pytest.fixture
    def engine(self):
        """Create counterfactual engine with default config."""
        return CounterfactualEngine()

    @pytest.fixture
    def prescription_with_violation(self):
        """Create a prescription that has a violation."""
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

    @pytest.fixture
    def dosage_violation(self):
        """Create a dosage limit violation."""
        return Violation(
            rule_id="DL_001",
            rule_type="dosage_limit",
            severity="high",
            description="Dosage exceeds daily limit",
            drug_codes=["C09AA"],
            drug_names=["依那普利"],
            actual_value="100mg",
            expected_value="不超过50mg",
        )

    @pytest.fixture
    def route_violation(self):
        """Create a route contraindication violation."""
        return Violation(
            rule_id="RC_001",
            rule_type="route_contraindication",
            severity="critical",
            description="Route not allowed",
            drug_codes=["A10A"],
            drug_names=["胰岛素"],
            actual_value="静推",
            expected_value="允许: 皮下注射, 微量泵入",
        )

    def test_engine_initialization(self, engine):
        """Test counterfactual engine initializes correctly."""
        assert engine is not None
        assert engine.dosage_limits is not None
        assert engine.drug_interactions is not None
        assert engine.route_alternatives is not None

    def test_enumerate_dosage_changes_returns_list(self, engine, prescription_with_violation, dosage_violation):
        """Test that enumerate_dosage_changes returns a list."""
        modifications = engine.enumerate_dosage_changes(
            prescription_with_violation, [dosage_violation]
        )
        assert isinstance(modifications, list)

    def test_enumerate_route_changes_returns_list(self, engine, prescription_with_violation, route_violation):
        """Test that enumerate_route_changes returns a list."""
        modifications = engine.enumerate_route_changes(
            prescription_with_violation, [route_violation]
        )
        assert isinstance(modifications, list)

    def test_enumerate_drug_substitutions_returns_list(self, engine, prescription_with_violation):
        """Test that enumerate_drug_substitutions returns a list."""
        # Create a drug interaction violation
        interaction_violation = Violation(
            rule_id="DI_001",
            rule_type="drug_interaction",
            severity="high",
            description="Drug interaction detected",
            drug_codes=["C09AA", "C09CA"],
            drug_names=["依那普利", "氯沙坦"],
        )
        modifications = engine.enumerate_drug_substitutions(
            prescription_with_violation, [interaction_violation]
        )
        assert isinstance(modifications, list)

    def test_generate_candidate_prescriptions_returns_list(self, engine, prescription_with_violation):
        """Test that generate_candidate_prescriptions returns a list."""
        violations = [
            Violation(
                rule_id="DL_001",
                rule_type="dosage_limit",
                severity="high",
                description="Dosage exceeds daily limit",
                drug_codes=["C09AA"],
                drug_names=["依那普利"],
            )
        ]
        candidates = engine.generate_candidate_prescriptions(
            prescription_with_violation, violations
        )
        assert isinstance(candidates, list)

    def test_prioritize_by_cost_sorts_candidates(self, engine):
        """Test that prioritize_by_cost sorts candidates by cost."""
        prescription = Prescription(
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

        # Create mock candidates with different costs
        candidates = [
            CandidatePrescription(
                prescription=prescription,
                modifications=[],
                total_cost=3.0,
            ),
            CandidatePrescription(
                prescription=prescription,
                modifications=[],
                total_cost=1.0,
            ),
            CandidatePrescription(
                prescription=prescription,
                modifications=[],
                total_cost=2.0,
            ),
        ]

        sorted_candidates = engine.prioritize_by_cost(candidates)
        assert sorted_candidates[0].total_cost == 1.0
        assert sorted_candidates[1].total_cost == 2.0
        assert sorted_candidates[2].total_cost == 3.0

    def test_filter_clinically_feasible_removes_invalid(self, engine):
        """Test that filter_clinically_feasible removes invalid candidates."""
        prescription = Prescription(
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

        # Candidate with same drug substitution (should be filtered)
        mod = Modification(
            modification_id="MOD_001",
            prescription_id="RX001",
            violation_id="DI_001",
            modification_type="drug_substitution",
            target_drug_code="C09AA",
            target_drug_name="依那普利",
            original_value="依那普利(C09AA)",
            new_value="依那普利(C09AA)",  # Same drug - should be filtered
            cost=2.0,
        )

        candidate = CandidatePrescription(
            prescription=prescription,
            modifications=[mod],
            total_cost=2.0,
        )

        feasible = engine.filter_clinically_feasible([candidate])
        # Should be empty since same drug substitution is not feasible
        assert len(feasible) == 0


class TestModification:
    """Test cases for Modification dataclass."""

    def test_modification_creation(self):
        """Test creating a Modification."""
        mod = Modification(
            modification_id="MOD_001",
            prescription_id="RX001",
            violation_id="DL_001",
            modification_type="dosage",
            target_drug_code="C09AA",
            target_drug_name="依那普利",
            original_value="100mg",
            new_value="50mg",
            cost=1.5,
            description="Reduce dosage to within limit",
        )

        assert mod.modification_id == "MOD_001"
        assert mod.prescription_id == "RX001"
        assert mod.modification_type == "dosage"
        assert mod.cost == 1.5

    def test_modification_to_dict(self):
        """Test Modification to_dict method."""
        mod = Modification(
            modification_id="MOD_001",
            prescription_id="RX001",
            violation_id="DL_001",
            modification_type="dosage",
            target_drug_code="C09AA",
            target_drug_name="依那普利",
            original_value="100mg",
            new_value="50mg",
            cost=1.5,
        )

        result = mod.to_dict()
        assert isinstance(result, dict)
        assert result["modification_id"] == "MOD_001"
        assert result["modification_type"] == "dosage"
        assert result["cost"] == 1.5


class TestCandidatePrescription:
    """Test cases for CandidatePrescription dataclass."""

    def test_candidate_prescription_creation(self):
        """Test creating a CandidatePrescription."""
        prescription = Prescription(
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

        candidate = CandidatePrescription(
            prescription=prescription,
            modifications=[],
            total_cost=1.0,
        )

        assert candidate.prescription == prescription
        assert candidate.total_cost == 1.0

    def test_candidate_prescription_to_dict(self):
        """Test CandidatePrescription to_dict method."""
        prescription = Prescription(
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

        candidate = CandidatePrescription(
            prescription=prescription,
            modifications=[],
            total_cost=1.0,
        )

        result = candidate.to_dict()
        assert isinstance(result, dict)
        assert result["prescription_id"] == "RX001"
        assert result["total_cost"] == 1.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])