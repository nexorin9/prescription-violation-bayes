"""Unit tests for Compliance Advisor module."""

import pytest
import sys
import os
from pathlib import Path

# Add project root to path (same pattern as integration tests)
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

from src.engine.compliance_advisor import (
    ComplianceAdvisor,
    ComplianceAdvice,
    ComplianceReport,
)
from src.engine.violation import Violation


class TestComplianceAdvisor:
    """Test cases for ComplianceAdvisor."""

    @pytest.fixture
    def advisor(self):
        """Create compliance advisor with default config."""
        return ComplianceAdvisor()

    def test_advisor_initialization(self, advisor):
        """Test compliance advisor initializes correctly."""
        assert advisor is not None
        assert advisor.counterfactual_engine is not None

    def test_empty_advice_returns_valid_object(self, advisor):
        """Test _empty_advice returns a valid ComplianceAdvice."""
        advice = advisor._empty_advice()
        assert isinstance(advice, ComplianceAdvice)
        assert advice.advice_id == "EMPTY"
        assert advice.priority == 99

    def test_count_by_severity(self, advisor):
        """Test _count_by_severity method."""
        violations = [
            Violation(
                rule_id="TEST_001",
                rule_type="dosage_limit",
                severity="critical",
                description="Critical violation",
            ),
            Violation(
                rule_id="TEST_002",
                rule_type="drug_interaction",
                severity="high",
                description="High violation",
            ),
            Violation(
                rule_id="TEST_003",
                rule_type="route_contraindication",
                severity="medium",
                description="Medium violation",
            ),
        ]

        counts = advisor._count_by_severity(violations)
        assert counts["critical"] == 1
        assert counts["high"] == 1
        assert counts["medium"] == 1
        assert counts["low"] == 0

    def test_generate_summary_report_no_violations(self, advisor):
        """Test generate_summary_report with no violations."""
        report = advisor.generate_summary_report(
            prescription_id="RX001",
            original_prob=0.1,
            violations=[],  # No violations
            modification_plan={},
        )

        assert isinstance(report, ComplianceReport)
        assert report.has_violations is False
        assert "未检测到合规问题" in report.summary


class TestComplianceAdvice:
    """Test cases for ComplianceAdvice dataclass."""

    def test_advice_creation(self):
        """Test creating a ComplianceAdvice."""
        advice = ComplianceAdvice(
            advice_id="ADV_001",
            advice_type="modification",
            priority=1,
            title="Test Advice",
            content="This is a test advice",
            expected_benefit="10% improvement",
        )

        assert advice.advice_id == "ADV_001"
        assert advice.advice_type == "modification"
        assert advice.priority == 1
        assert advice.title == "Test Advice"

    def test_advice_to_dict(self):
        """Test ComplianceAdvice to_dict method."""
        advice = ComplianceAdvice(
            advice_id="ADV_001",
            advice_type="modification",
            priority=1,
            title="Test Advice",
            content="This is a test advice",
            expected_benefit="10% improvement",
        )

        result = advice.to_dict()
        assert isinstance(result, dict)
        assert result["advice_id"] == "ADV_001"
        assert result["advice_type"] == "modification"
        assert result["priority"] == 1


class TestComplianceReport:
    """Test cases for ComplianceReport dataclass."""

    def test_report_creation(self):
        """Test creating a ComplianceReport."""
        report = ComplianceReport(
            prescription_id="RX001",
            original_violation_prob=0.35,
            has_violations=True,
        )

        assert report.prescription_id == "RX001"
        assert report.original_violation_prob == 0.35
        assert report.has_violations is True
        assert report.advice_list == []

    def test_report_to_dict(self):
        """Test ComplianceReport to_dict method."""
        report = ComplianceReport(
            prescription_id="RX001",
            original_violation_prob=0.35,
            has_violations=True,
            summary="Test summary",
        )

        result = report.to_dict()
        assert isinstance(result, dict)
        assert result["prescription_id"] == "RX001"
        assert result["original_violation_prob"] == 0.35
        assert result["has_violations"] is True
        assert result["summary"] == "Test summary"

    def test_report_to_text(self):
        """Test ComplianceReport to_text method."""
        report = ComplianceReport(
            prescription_id="RX001",
            original_violation_prob=0.35,
            has_violations=True,
        )

        text = report.to_text()
        assert isinstance(text, str)
        assert "RX001" in text
        assert "35" in text  # Original probability

    def test_report_to_text_no_violations(self):
        """Test ComplianceReport to_text when no violations."""
        report = ComplianceReport(
            prescription_id="RX001",
            original_violation_prob=0.1,
            has_violations=False,
        )

        text = report.to_text()
        assert "无违规问题" in text or "✓" in text


class TestFormatAdviceText:
    """Test cases for format_advice_text method."""

    def test_format_advice_text(self):
        """Test formatting advice as text."""
        advisor = ComplianceAdvisor()
        advice = ComplianceAdvice(
            advice_id="ADV_001",
            advice_type="modification",
            priority=1,
            title="调整剂量",
            content="将日剂量从100mg降至50mg",
            expected_benefit="预计提升 50%",
        )

        text = advisor.format_advice_text(advice)
        assert isinstance(text, str)
        assert "调整剂量" in text
        assert "100mg" in text
        assert "50mg" in text

    def test_format_advice_text_without_benefit(self):
        """Test formatting advice without expected benefit."""
        advisor = ComplianceAdvisor()
        advice = ComplianceAdvice(
            advice_id="ADV_001",
            advice_type="modification",
            priority=1,
            title="调整剂量",
            content="将日剂量从100mg降至50mg",
            expected_benefit="",  # No benefit
        )

        text = advisor.format_advice_text(advice)
        assert isinstance(text, str)
        assert "调整剂量" in text


if __name__ == "__main__":
    pytest.main([__file__, "-v"])