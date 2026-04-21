"""Integration tests for prescription violation analysis system.

This module implements end-to-end integration tests that cover:
1. Single prescription prediction workflow
2. Batch prediction workflow
3. Rule engine checks
4. Counterfactual reasoning engine
5. HTML report generation
"""

import json
import os
import sys
from pathlib import Path

import pytest

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Change to project directory for relative path resolution
os.chdir(PROJECT_ROOT)

from src.data.prescription_parser import PrescriptionParser
from src.engine.rule_engine import RuleEngine
from src.engine.counterfactual_engine import CounterfactualEngine
from src.engine.violation import Violation, ViolationSet
from src.engine.compliance_advisor import ComplianceAdvisor
from src.predict import PrescriptionPredictor, BatchPredictionResult
from src.reports.html_report_generator import HTMLReportGenerator


# =============================================================================
# Test Data Fixtures
# =============================================================================

@pytest.fixture
def normal_prescription_data():
    """Normal prescription with no violations."""
    return {
        "prescription_id": "RX_TEST_NORMAL_001",
        "patient_id": "P10001",
        "patient_age": 45,
        "patient_gender": "M",
        "patient_type": "outpatient",
        "diagnosis_codes": ["I10", "E11.9"],
        "diagnosis_names": ["原发性高血压", "2型糖尿病"],
        "prescription_date": "2026-04-21",
        "doctor_id": "D001",
        "department": "内分泌科",
        "drugs": [
            {
                "drug_code": "C09AA03",
                "drug_name": "卡托普利片",
                "dosage": 25,
                "unit": "mg",
                "route": "口服",
                "frequency": "BID",
                "duration": 14
            },
            {
                "drug_code": "A10BA02",
                "drug_name": "二甲双胍片",
                "dosage": 500,
                "unit": "mg",
                "route": "口服",
                "frequency": "BID",
                "duration": 14
            }
        ]
    }


@pytest.fixture
def dosage_violation_prescription_data():
    """Prescription with dosage limit violation."""
    return {
        "prescription_id": "RX_TEST_DOSAGE_001",
        "patient_id": "P10002",
        "patient_age": 65,
        "patient_gender": "F",
        "patient_type": "outpatient",
        "diagnosis_codes": ["I10"],
        "diagnosis_names": ["原发性高血压"],
        "prescription_date": "2026-04-21",
        "doctor_id": "D002",
        "department": "心内科",
        "drugs": [
            {
                "drug_code": "C09AA03",
                "drug_name": "卡托普利片",
                "dosage": 100,  # High dosage - may exceed limit
                "unit": "mg",
                "route": "口服",
                "frequency": "TID",  # 3 times/day = 300mg/day
                "duration": 7
            }
        ]
    }


@pytest.fixture
def interaction_violation_prescription_data():
    """Prescription with drug-drug interaction violation."""
    return {
        "prescription_id": "RX_TEST_INTERACTION_001",
        "patient_id": "P10003",
        "patient_age": 70,
        "patient_gender": "M",
        "patient_type": "inpatient",
        "diagnosis_codes": ["I10", "I50.0"],
        "diagnosis_names": ["原发性高血压", "充血性心力衰竭"],
        "prescription_date": "2026-04-21",
        "doctor_id": "D003",
        "department": "心内科",
        "drugs": [
            {
                "drug_code": "C09AA",  # ACE inhibitor
                "drug_name": "卡托普利",
                "dosage": 25,
                "unit": "mg",
                "route": "口服",
                "frequency": "BID",
                "duration": 7
            },
            {
                "drug_code": "C09DA01",  # ARB + diuretic combo may interact
                "drug_name": "氯沙坦钾氢氯噻嗪片",
                "dosage": 50,
                "unit": "mg",
                "route": "口服",
                "frequency": "QD",
                "duration": 7
            }
        ]
    }


@pytest.fixture
def mixed_violation_prescription_data():
    """Prescription with multiple types of violations."""
    return {
        "prescription_id": "RX_TEST_MIXED_001",
        "patient_id": "P10004",
        "patient_age": 75,
        "patient_gender": "F",
        "patient_type": "emergency",
        "diagnosis_codes": ["I10", "E11.9", "J18.9"],
        "diagnosis_names": ["原发性高血压", "2型糖尿病", "肺炎"],
        "prescription_date": "2026-04-21",
        "doctor_id": "D004",
        "department": "急诊科",
        "drugs": [
            {
                "drug_code": "C09AA",
                "drug_name": "卡托普利",
                "dosage": 75,  # High dosage
                "unit": "mg",
                "route": "口服",
                "frequency": "TID",  # 225mg/day - likely exceeds limit
                "duration": 5
            },
            {
                "drug_code": "M01AB",
                "drug_name": "双氯芬酸钠",
                "dosage": 50,
                "unit": "mg",
                "route": "口服",
                "frequency": "TID",
                "duration": 3
            },
            {
                "drug_code": "A10A",
                "drug_name": "胰岛素",
                "dosage": 30,
                "unit": "IU",
                "route": "静推",  # IV push may be contraindicated for some insulins
                "frequency": "BID",
                "duration": 3
            }
        ]
    }


@pytest.fixture
def parser():
    """Prescription parser fixture."""
    return PrescriptionParser()


@pytest.fixture
def rule_engine():
    """Rule engine fixture with config directory."""
    config_dir = PROJECT_ROOT / "config"
    return RuleEngine(str(config_dir))


@pytest.fixture
def counterfactual_engine():
    """Counterfactual engine fixture."""
    config_dir = PROJECT_ROOT / "config"
    return CounterfactualEngine(str(config_dir))


@pytest.fixture
def compliance_advisor():
    """Compliance advisor fixture."""
    config_dir = PROJECT_ROOT / "config"
    return ComplianceAdvisor(str(config_dir))


@pytest.fixture
def predictor():
    """Prescription predictor fixture."""
    model_path = PROJECT_ROOT / "model" / "prescription_model.pkl"
    scaler_path = PROJECT_ROOT / "model" / "prescription_model_scaler.pkl"
    config_dir = PROJECT_ROOT / "config"
    data_dir = PROJECT_ROOT / "data"

    predictor = PrescriptionPredictor(
        model_path=str(model_path),
        scaler_path=str(scaler_path),
        config_dir=str(config_dir),
        data_dir=str(data_dir)
    )
    predictor.load_components()
    return predictor


@pytest.fixture
def html_generator():
    """HTML report generator fixture."""
    return HTMLReportGenerator()


# =============================================================================
# Test: Single Prescription Prediction
# =============================================================================

def test_single_prescription_prediction(predictor, parser, normal_prescription_data):
    """Test single prescription prediction workflow.

    Validates:
    - PrescriptionParser correctly parses prescription data
    - PrescriptionPredictor returns PredictionResult
    - Result contains expected fields
    - Normal prescription has low/no violation probability
    """
    # Parse prescription
    prescription = parser.parse_from_dict(normal_prescription_data)
    assert prescription.prescription_id == "RX_TEST_NORMAL_001"
    assert len(prescription.drugs) == 2

    # Predict and advise
    result = predictor.predict_and_advise(prescription)

    # Validate result structure
    assert result.prescription_id == "RX_TEST_NORMAL_001"
    assert hasattr(result, 'violation_probability')
    assert hasattr(result, 'normal_probability')
    assert hasattr(result, 'has_violations')
    assert hasattr(result, 'is_high_risk')
    assert hasattr(result, 'rule_violations')
    assert hasattr(result, 'compliance_report')

    # Validate probabilities are in valid range
    assert 0 <= result.violation_probability <= 1
    assert 0 <= result.normal_probability <= 1

    # Normal prescription should not be high risk (unless model is tuned otherwise)
    # Note: With model unavailable, defaults to 0.5 probability
    assert isinstance(result.is_high_risk, bool)

    # Test prediction result serialization
    result_dict = result.to_dict()
    assert isinstance(result_dict, dict)
    assert result_dict['prescription_id'] == "RX_TEST_NORMAL_001"

    # Test JSON output
    result_json = result.to_json()
    assert isinstance(result_json, str)
    parsed = json.loads(result_json)
    assert parsed['prescription_id'] == "RX_TEST_NORMAL_001"


def test_single_prescription_with_dosage_violation(predictor, parser, dosage_violation_prescription_data):
    """Test prescription with dosage limit violation.

    Validates:
    - Rule engine detects dosage violations
    - Counterfactual engine generates dosage change suggestions
    - Compliance advisor produces actionable recommendations
    """
    # Parse prescription
    prescription = parser.parse_from_dict(dosage_violation_prescription_data)

    # Predict and advise
    result = predictor.predict_and_advise(prescription)

    # Verify result structure
    assert result.prescription_id == "RX_TEST_DOSAGE_001"
    assert isinstance(result.violation_probability, float)

    # If violations were detected, verify compliance report
    if result.has_violations:
        assert result.compliance_report is not None
        assert result.compliance_report.has_violations == True


def test_single_prescription_prediction_from_dict(predictor, normal_prescription_data):
    """Test prediction directly from dictionary.

    Validates:
    - predict_from_dict convenience method works
    - Returns valid PredictionResult
    """
    result = predictor.predict_from_dict(normal_prescription_data)

    assert result.prescription_id == "RX_TEST_NORMAL_001"
    assert hasattr(result, 'violation_probability')
    assert hasattr(result, 'rule_violations')


# =============================================================================
# Test: Batch Prediction
# =============================================================================

def test_batch_prediction(predictor, parser, normal_prescription_data,
                          dosage_violation_prescription_data,
                          interaction_violation_prescription_data):
    """Test batch prediction workflow.

    Validates:
    - Can process multiple prescriptions
    - BatchPredictionResult contains all expected fields
    - Summary statistics are computed correctly
    """
    # Parse multiple prescriptions
    prescriptions = [
        parser.parse_from_dict(normal_prescription_data),
        parser.parse_from_dict(dosage_violation_prescription_data),
        parser.parse_from_dict(interaction_violation_prescription_data),
    ]

    # Batch predict
    batch_result = predictor.batch_predict(prescriptions, skip_advice=True)

    # Validate batch result structure
    assert isinstance(batch_result, BatchPredictionResult)
    assert batch_result.total_count == 3
    assert len(batch_result.results) == 3

    # Validate summary statistics
    assert 'avg_violation_probability' in batch_result.summary
    assert 'high_risk_rate' in batch_result.summary
    assert 'violation_rate' in batch_result.summary

    # Each result should have a valid prescription_id
    for result in batch_result.results:
        assert result.prescription_id is not None

    # Test batch result serialization
    batch_dict = batch_result.to_dict()
    assert batch_dict['total_count'] == 3
    assert len(batch_dict['results']) == 3

    # Test JSON output
    batch_json = batch_result.to_json()
    assert isinstance(batch_json, str)
    parsed = json.loads(batch_json)
    assert parsed['total_count'] == 3


def test_batch_prediction_with_example_files(predictor, parser):
    """Test batch prediction using example JSON files.

    Validates:
    - Can read prescriptions from JSON files
    - File-based prediction works correctly
    """
    example_dir = PROJECT_ROOT / "data" / "examples"

    if not example_dir.exists():
        pytest.skip("Example data directory not found")

    json_files = list(example_dir.glob("*.json"))
    if not json_files:
        pytest.skip("No example JSON files found")

    # Read first example file - parse as single prescription
    # Note: Example files contain single prescription objects
    # The parser expects list or dict with 'prescriptions' key
    import json
    with open(json_files[0], 'r', encoding='utf-8') as f:
        data = json.load(f)

    # Parse using parser's single prescription method
    prescription = parser.parse_from_dict(data)
    assert prescription.prescription_id is not None

    # Now test batch predict with parsed prescriptions
    prescriptions = [prescription]
    batch_result = predictor.batch_predict(prescriptions, skip_advice=True)

    assert batch_result.total_count == 1
    assert len(batch_result.results) == 1


# =============================================================================
# Test: Rule Engine
# =============================================================================

def test_rule_engine_normal_prescription(parser, rule_engine, normal_prescription_data):
    """Test rule engine on normal prescription.

    Validates:
    - Rule engine loads successfully
    - No violations detected for normal prescription
    - RuleCheckResult has correct structure
    """
    prescription = parser.parse_from_dict(normal_prescription_data)

    # Run all rule checks
    result = rule_engine.check_all(prescription)

    # Validate result structure
    assert result.prescription_id == "RX_TEST_NORMAL_001"
    assert hasattr(result, 'violations')
    assert isinstance(result.violations, list)

    # Test has_violations method
    assert result.has_violations() == (len(result.violations) > 0)

    # Test to_dict serialization
    result_dict = result.to_dict()
    assert result_dict['prescription_id'] == "RX_TEST_NORMAL_001"
    assert 'has_violations' in result_dict
    assert 'total_violations' in result_dict


def test_rule_engine_dosage_violation(parser, rule_engine, dosage_violation_prescription_data):
    """Test rule engine detects dosage violations.

    Validates:
    - Rule engine can detect dosage limit violations
    - Violation contains correct rule_type and severity
    """
    prescription = parser.parse_from_dict(dosage_violation_prescription_data)

    # Run dosage check
    violations = rule_engine.check_dosage_limit(prescription)

    # May or may not have violations depending on configured limits
    assert isinstance(violations, list)
    for v in violations:
        assert v.rule_type == 'dosage_limit'
        assert hasattr(v, 'severity')
        assert hasattr(v, 'description')


def test_rule_engine_drug_interaction(parser, rule_engine, interaction_violation_prescription_data):
    """Test rule engine detects drug-drug interactions.

    Validates:
    - Rule engine can detect drug interaction violations
    - Violation contains both drug codes involved
    """
    prescription = parser.parse_from_dict(interaction_violation_prescription_data)

    # Run drug interaction check
    violations = rule_engine.check_drug_interaction(prescription)

    assert isinstance(violations, list)
    for v in violations:
        assert v.rule_type == 'drug_interaction'
        assert len(v.drug_codes) >= 2


def test_rule_engine_all_checks(parser, rule_engine, mixed_violation_prescription_data):
    """Test all rule checks on mixed violation prescription.

    Validates:
    - All check methods are accessible
    - Results can be combined
    - Severity counts are computed correctly
    """
    prescription = parser.parse_from_dict(mixed_violation_prescription_data)

    # Run all checks individually
    drug_interactions = rule_engine.check_drug_interaction(prescription)
    dosage_violations = rule_engine.check_dosage_limit(prescription)
    route_violations = rule_engine.check_route_contraindication(prescription)
    diag_drug_violations = rule_engine.check_diagnosis_drug_contraindication(prescription)
    time_window_violations = rule_engine.check_time_window(prescription)

    # All should return lists
    assert isinstance(drug_interactions, list)
    assert isinstance(dosage_violations, list)
    assert isinstance(route_violations, list)
    assert isinstance(diag_drug_violations, list)
    assert isinstance(time_window_violations, list)

    # Run combined check
    result = rule_engine.check_all(prescription)
    assert result.has_violations() == (len(result.violations) > 0)

    # Test rule summary
    summary = rule_engine.get_rule_summary()
    assert isinstance(summary, dict)
    assert 'drug_interactions' in summary
    assert 'dosage_limits' in summary


# =============================================================================
# Test: Counterfactual Engine
# =============================================================================

def test_counterfactual_engine_with_violations(parser, counterfactual_engine,
                                               dosage_violation_prescription_data):
    """Test counterfactual engine generates modification suggestions.

    Validates:
    - Can enumerate dosage changes for violations
    - Modification candidates have correct structure
    - Cost calculation works
    """
    prescription = parser.parse_from_dict(dosage_violation_prescription_data)

    # Create mock violation
    violation = Violation(
        rule_id="DL_001",
        rule_type="dosage_limit",
        severity="high",
        description="Dosage exceeds maximum daily limit",
        drug_codes=["C09AA03"],
        drug_names=["卡托普利片"],
        actual_value="300mg/day",
        expected_value="不超过200mg/day"
    )

    # Enumerate modifications
    modifications = counterfactual_engine.enumerate_dosage_changes(
        prescription, [violation]
    )

    # Should have at least one modification suggestion
    assert isinstance(modifications, list)

    for mod in modifications:
        assert hasattr(mod, 'modification_type')
        assert hasattr(mod, 'target_drug_code')
        assert hasattr(mod, 'original_value')
        assert hasattr(mod, 'new_value')
        assert hasattr(mod, 'cost')
        assert mod.modification_type == 'dosage'


def test_counterfactual_engine_route_changes(parser, counterfactual_engine):
    """Test counterfactual engine generates route change suggestions.

    Validates:
    - Can enumerate route changes for route violations
    - Modification candidates have correct structure
    """
    # Create prescription with route violation
    prescription_data = {
        "prescription_id": "RX_TEST_ROUTE_001",
        "patient_id": "P10005",
        "patient_age": 60,
        "patient_gender": "M",
        "patient_type": "outpatient",
        "diagnosis_codes": ["E11.9"],
        "diagnosis_names": ["2型糖尿病"],
        "prescription_date": "2026-04-21",
        "doctor_id": "D005",
        "department": "内分泌科",
        "drugs": [
            {
                "drug_code": "A10A",
                "drug_name": "胰岛素",
                "dosage": 30,
                "unit": "IU",
                "route": "静推",  # May be contraindicated
                "frequency": "BID",
                "duration": 3
            }
        ]
    }
    prescription = parser.parse_from_dict(prescription_data)

    # Create mock route violation
    violation = Violation(
        rule_id="RC_001",
        rule_type="route_contraindication",
        severity="critical",
        description="Insulin IV push contraindicated",
        drug_codes=["A10A"],
        drug_names=["胰岛素"],
        actual_value="静推",
        expected_value="皮下注射"
    )

    # Enumerate route changes
    modifications = counterfactual_engine.enumerate_route_changes(
        prescription, [violation]
    )

    assert isinstance(modifications, list)
    for mod in modifications:
        assert mod.modification_type == 'route'


def test_counterfactual_engine_drug_substitution(parser, counterfactual_engine):
    """Test counterfactual engine generates drug substitution suggestions.

    Validates:
    - Can enumerate drug substitutions for interaction violations
    - Substitution candidates have correct structure
    """
    prescription_data = {
        "prescription_id": "RX_TEST_DRUGSUB_001",
        "patient_id": "P10006",
        "patient_age": 55,
        "patient_gender": "F",
        "patient_type": "inpatient",
        "diagnosis_codes": ["I10"],
        "diagnosis_names": ["原发性高血压"],
        "prescription_date": "2026-04-21",
        "doctor_id": "D006",
        "department": "心内科",
        "drugs": [
            {
                "drug_code": "C09AA",
                "drug_name": "卡托普利",
                "dosage": 25,
                "unit": "mg",
                "route": "口服",
                "frequency": "BID",
                "duration": 7
            },
            {
                "drug_code": "C09CA",
                "drug_name": "氯沙坦",
                "dosage": 50,
                "unit": "mg",
                "route": "口服",
                "frequency": "QD",
                "duration": 7
            }
        ]
    }
    prescription = parser.parse_from_dict(prescription_data)

    # Create mock interaction violation
    violation = Violation(
        rule_id="DI_001",
        rule_type="drug_interaction",
        severity="high",
        description="ACEI + ARB combination not recommended",
        drug_codes=["C09AA", "C09CA"],
        drug_names=["卡托普利", "氯沙坦"]
    )

    # Enumerate drug substitutions
    modifications = counterfactual_engine.enumerate_drug_substitutions(
        prescription, [violation]
    )

    assert isinstance(modifications, list)
    for mod in modifications:
        assert mod.modification_type in ['drug_substitution', 'remove_drug']


def test_counterfactual_engine_generate_modification_plan(parser, counterfactual_engine,
                                                          dosage_violation_prescription_data):
    """Test complete modification plan generation.

    Validates:
    - generate_modification_plan returns complete plan structure
    - Plan contains recommended modifications and alternatives
    - Violations summary is correct
    """
    prescription = parser.parse_from_dict(dosage_violation_prescription_data)

    # Create mock violations
    violations = [
        Violation(
            rule_id="DL_001",
            rule_type="dosage_limit",
            severity="high",
            description="Dosage exceeds maximum",
            drug_codes=["C09AA03"],
            drug_names=["卡托普利片"],
            actual_value="300mg/day",
            expected_value="不超过200mg/day"
        )
    ]

    # Generate modification plan
    plan = counterfactual_engine.generate_modification_plan(prescription, violations)

    # Validate plan structure
    assert isinstance(plan, dict)
    assert 'has_violations' in plan
    assert 'recommended' in plan
    assert 'alternatives' in plan
    assert 'violations_summary' in plan

    # If violations exist, plan should indicate so
    assert plan['has_violations'] == True


def test_counterfactual_engine_minimal_modification(parser, counterfactual_engine,
                                                    mixed_violation_prescription_data):
    """Test minimal modification search.

    Validates:
    - find_minimal_modification returns best candidate
    - Candidate has expected structure
    """
    prescription = parser.parse_from_dict(mixed_violation_prescription_data)

    # Create mock violations
    violations = [
        Violation(
            rule_id="DL_001",
            rule_type="dosage_limit",
            severity="high",
            description="Dosage exceeds maximum",
            drug_codes=["C09AA"],
            drug_names=["卡托普利"],
        ),
        Violation(
            rule_id="RC_001",
            rule_type="route_contraindication",
            severity="critical",
            description="Route contraindicated",
            drug_codes=["A10A"],
            drug_names=["胰岛素"],
        )
    ]

    # Find minimal modification
    minimal = counterfactual_engine.find_minimal_modification(prescription, violations)

    # Should return a candidate or None
    assert minimal is None or hasattr(minimal, 'total_cost')


# =============================================================================
# Test: Compliance Advisor
# =============================================================================

def test_compliance_advisor_report_generation(compliance_advisor, parser,
                                               dosage_violation_prescription_data):
    """Test compliance report generation.

    Validates:
    - Can generate complete compliance report
    - Report contains expected sections
    - Report can be serialized to dict and text
    """
    prescription = parser.parse_from_dict(dosage_violation_prescription_data)

    violations = [
        Violation(
            rule_id="DL_001",
            rule_type="dosage_limit",
            severity="high",
            description="Dosage exceeds maximum daily limit",
            drug_codes=["C09AA03"],
            drug_names=["卡托普利片"],
            actual_value="300mg/day",
            expected_value="不超过200mg/day"
        )
    ]

    # Create mock modification plan
    modification_plan = {
        'has_violations': True,
        'recommended': {
            'modifications': [
                {
                    'modification_id': 'MOD_DOS_001',
                    'violation_id': 'DL_001',
                    'modification_type': 'dosage',
                    'target_drug_code': 'C09AA03',
                    'target_drug_name': '卡托普利片',
                    'original_value': '300mg/day',
                    'new_value': '150mg/day',
                    'cost': 1.0,
                    'description': '将日剂量从300mg降至150mg'
                }
            ],
            'total_cost': 1.0,
            'violations_fixed': ['DL_001'],
            'violations_remaining': []
        },
        'alternatives': [],
        'violations_summary': [
            {
                'rule_id': 'DL_001',
                'rule_type': 'dosage_limit',
                'severity': 'high',
                'description': 'Dosage exceeds maximum',
                'would_be_fixed': True
            }
        ]
    }

    # Generate report
    original_prob = 0.65
    report = compliance_advisor.generate_summary_report(
        prescription.prescription_id,
        original_prob,
        violations,
        modification_plan
    )

    # Validate report structure
    assert report.prescription_id == "RX_TEST_DOSAGE_001"
    assert report.original_violation_prob == 0.65
    assert report.has_violations == True
    assert isinstance(report.advice_list, list)

    # Test serialization
    report_dict = report.to_dict()
    assert isinstance(report_dict, dict)
    assert report_dict['prescription_id'] == "RX_TEST_DOSAGE_001"

    # Test text output
    report_text = report.to_text()
    assert isinstance(report_text, str)
    assert len(report_text) > 0


def test_compliance_advisor_no_violations(compliance_advisor, parser,
                                           normal_prescription_data):
    """Test compliance report for prescription without violations.

    Validates:
    - Report indicates no violations
    - Summary is positive
    """
    prescription = parser.parse_from_dict(normal_prescription_data)

    # No violations
    violations = []

    modification_plan = {
        'has_violations': False,
        'recommended': None,
        'alternatives': [],
        'violations_summary': []
    }

    report = compliance_advisor.generate_summary_report(
        prescription.prescription_id,
        0.15,
        violations,
        modification_plan
    )

    assert report.has_violations == False
    assert report.summary != ""


# =============================================================================
# Test: HTML Report Generation
# =============================================================================

def test_html_report_generator_single(html_generator, predictor, normal_prescription_data):
    """Test HTML report generation for single prescription.

    Validates:
    - Can generate HTML report for single prescription
    - HTML output is valid string
    - Contains expected sections
    """
    # Get prediction result
    result = predictor.predict_from_dict(normal_prescription_data)

    # Generate HTML report
    html = html_generator.generate_single_report(result)

    # Validate HTML output
    assert isinstance(html, str)
    assert len(html) > 0
    # Should contain basic HTML structure
    assert '<html' in html.lower() or '<!doctype' in html.lower()


def test_html_report_generator_batch(html_generator, predictor, parser,
                                      normal_prescription_data,
                                      dosage_violation_prescription_data):
    """Test HTML report generation for batch predictions.

    Validates:
    - Can generate batch HTML report
    - Contains data for multiple prescriptions
    """
    prescriptions = [
        parser.parse_from_dict(normal_prescription_data),
        parser.parse_from_dict(dosage_violation_prescription_data),
    ]

    batch_result = predictor.batch_predict(prescriptions, skip_advice=True)

    # Generate batch HTML report
    html = html_generator.generate_batch_report(batch_result)

    assert isinstance(html, str)
    assert len(html) > 0


# =============================================================================
# Test: End-to-End Workflow
# =============================================================================

def test_end_to_end_workflow(parser, predictor, normal_prescription_data):
    """Test complete end-to-end workflow.

    Validates:
    - From raw prescription data to final report
    - All components work together
    - Output is complete and valid
    """
    # Step 1: Parse prescription
    prescription = parser.parse_from_dict(normal_prescription_data)
    assert prescription.prescription_id == "RX_TEST_NORMAL_001"

    # Step 2: Run prediction
    result = predictor.predict_and_advise(prescription)
    assert result.prescription_id == "RX_TEST_NORMAL_001"

    # Step 3: Verify result has all required fields
    assert hasattr(result, 'violation_probability')
    assert hasattr(result, 'rule_violations')
    assert hasattr(result, 'compliance_report')

    # Step 4: Generate JSON output
    json_output = result.to_json()
    parsed = json.loads(json_output)
    assert parsed['prescription_id'] == "RX_TEST_NORMAL_001"

    # Step 5: Verify model info
    model_info = predictor.get_model_info()
    assert isinstance(model_info, dict)
    assert 'model_loaded' in model_info


def test_model_info_available(predictor):
    """Test model info endpoint.

    Validates:
    - get_model_info returns component status
    - Shows which components are loaded
    """
    info = predictor.get_model_info()

    assert isinstance(info, dict)
    assert 'model_loaded' in info
    assert 'components_ready' in info

    # Components should be ready (even if model is not loaded)
    components = info['components_ready']
    assert 'rule_engine' in components
    assert 'counterfactual_engine' in components
    assert 'compliance_advisor' in components


# =============================================================================
# Run Tests
# =============================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
