"""Violation data structures for prescription checking results.

This module provides standardized violation data structures that can be used
across the rule engine, counterfactual engine, and compliance advisor.
"""

import json
from enum import Enum
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Any, Optional


class Severity(Enum):
    """Severity levels for rule violations."""
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"

    def __lt__(self, other: "Severity") -> bool:
        """Compare severity levels for sorting."""
        order = [Severity.LOW, Severity.MEDIUM, Severity.HIGH, Severity.CRITICAL]
        return order.index(self) < order.index(other)

    def __le__(self, other: "Severity") -> bool:
        return self == other or self < other

    def __gt__(self, other: "Severity") -> bool:
        return order.index(self) > order.index(other)

    def __ge__(self, other: "Severity") -> bool:
        return self == other or self > other


@dataclass
class Violation:
    """Represents a single rule violation.

    Attributes:
        rule_id: Unique identifier for the violated rule.
        rule_type: Type of rule violated (drug_interaction, dosage_limit, etc.).
        severity: Severity level of the violation.
        description: Human-readable description of the violation.
        drug_codes: List of drug codes involved in the violation.
        drug_names: List of drug names involved in the violation.
        diagnosis_codes: List of diagnosis codes related to the violation.
        actual_value: The actual value that violated the rule.
        expected_value: The expected/correct value.
        recommendation: Suggested fix for the violation.
    """
    rule_id: str
    rule_type: str
    severity: str
    description: str
    drug_codes: List[str] = field(default_factory=list)
    drug_names: List[str] = field(default_factory=list)
    diagnosis_codes: List[str] = field(default_factory=list)
    actual_value: Optional[Any] = None
    expected_value: Optional[Any] = None
    recommendation: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """Convert violation to dictionary.

        Returns:
            Dictionary representation of the violation.
        """
        return {
            'rule_id': self.rule_id,
            'rule_type': self.rule_type,
            'severity': self.severity,
            'description': self.description,
            'drug_codes': self.drug_codes,
            'drug_names': self.drug_names,
            'diagnosis_codes': self.diagnosis_codes,
            'actual_value': self.actual_value,
            'expected_value': self.expected_value,
            'recommendation': self.recommendation,
        }

    def to_json(self) -> str:
        """Convert violation to JSON string.

        Returns:
            JSON string representation of the violation.
        """
        return json.dumps(self.to_dict(), ensure_ascii=False)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Violation":
        """Create a Violation from a dictionary.

        Args:
            data: Dictionary containing violation data.

        Returns:
            Violation instance.
        """
        return cls(
            rule_id=data.get('rule_id', ''),
            rule_type=data.get('rule_type', ''),
            severity=data.get('severity', 'medium'),
            description=data.get('description', ''),
            drug_codes=data.get('drug_codes', []),
            drug_names=data.get('drug_names', []),
            diagnosis_codes=data.get('diagnosis_codes', []),
            actual_value=data.get('actual_value'),
            expected_value=data.get('expected_value'),
            recommendation=data.get('recommendation', ''),
        )

    @classmethod
    def from_rule_violation(cls, rule_violation) -> "Violation":
        """Create a Violation from a RuleViolation (rule_engine.py).

        Args:
            rule_violation: RuleViolation instance from rule_engine.py.

        Returns:
            Violation instance.
        """
        return cls(
            rule_id=rule_violation.rule_id,
            rule_type=rule_violation.rule_type,
            severity=rule_violation.severity,
            description=rule_violation.description,
            drug_codes=rule_violation.drug_codes,
            drug_names=rule_violation.drug_names,
            diagnosis_codes=rule_violation.diagnosis_codes,
            actual_value=rule_violation.actual_value,
            expected_value=rule_violation.expected_value,
            recommendation=rule_violation.recommendation,
        )

    def get_severity_enum(self) -> Severity:
        """Get Severity enum from string.

        Returns:
            Severity enum value.
        """
        try:
            return Severity(self.severity.lower())
        except ValueError:
            return Severity.MEDIUM


@dataclass
class ViolationSet:
    """A collection of violations for a prescription.

    Attributes:
        prescription_id: ID of the prescription that was checked.
        violations: List of violations found.
        checked_at: Timestamp when the check was performed.
    """
    prescription_id: str
    violations: List[Violation] = field(default_factory=list)
    checked_at: str = ""

    def has_violations(self) -> bool:
        """Check if any violations were found.

        Returns:
            True if there are violations, False otherwise.
        """
        return len(self.violations) > 0

    def get_violation_count(self) -> int:
        """Get total number of violations.

        Returns:
            Number of violations.
        """
        return len(self.violations)

    def get_critical_count(self) -> int:
        """Get count of critical severity violations.

        Returns:
            Number of critical violations.
        """
        return sum(1 for v in self.violations if v.severity == 'critical')

    def get_high_count(self) -> int:
        """Get count of high severity violations.

        Returns:
            Number of high severity violations.
        """
        return sum(1 for v in self.violations if v.severity == 'high')

    def get_medium_count(self) -> int:
        """Get count of medium severity violations.

        Returns:
            Number of medium severity violations.
        """
        return sum(1 for v in self.violations if v.severity == 'medium')

    def get_low_count(self) -> int:
        """Get count of low severity violations.

        Returns:
            Number of low severity violations.
        """
        return sum(1 for v in self.violations if v.severity == 'low')

    def get_by_rule_type(self, rule_type: str) -> List[Violation]:
        """Get violations filtered by rule type.

        Args:
            rule_type: The rule type to filter by.

        Returns:
            List of matching violations.
        """
        return [v for v in self.violations if v.rule_type == rule_type]

    def get_by_severity(self, severity: str) -> List[Violation]:
        """Get violations filtered by severity.

        Args:
            severity: The severity level to filter by.

        Returns:
            List of matching violations.
        """
        return [v for v in self.violations if v.severity == severity]

    def sort_by_severity(self, descending: bool = True) -> None:
        """Sort violations by severity.

        Args:
            descending: If True, sort from highest to lowest severity.
        """
        severity_order = {
            'critical': 0,
            'high': 1,
            'medium': 2,
            'low': 3
        }
        self.violations.sort(
            key=lambda v: severity_order.get(v.severity, 99),
            reverse=descending
        )

    def to_dict(self) -> Dict[str, Any]:
        """Convert violation set to dictionary.

        Returns:
            Dictionary representation of the violation set.
        """
        return {
            'prescription_id': self.prescription_id,
            'has_violations': self.has_violations(),
            'total_violations': self.get_violation_count(),
            'critical_count': self.get_critical_count(),
            'high_count': self.get_high_count(),
            'medium_count': self.get_medium_count(),
            'low_count': self.get_low_count(),
            'checked_at': self.checked_at,
            'violations': [v.to_dict() for v in self.violations]
        }

    def to_json(self) -> str:
        """Convert violation set to JSON string.

        Returns:
            JSON string representation.
        """
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ViolationSet":
        """Create a ViolationSet from a dictionary.

        Args:
            data: Dictionary containing violation set data.

        Returns:
            ViolationSet instance.
        """
        violations = [
            Violation.from_dict(v) for v in data.get('violations', [])
        ]
        return cls(
            prescription_id=data.get('prescription_id', ''),
            violations=violations,
            checked_at=data.get('checked_at', ''),
        )

    @classmethod
    def from_rule_check_result(cls, result) -> "ViolationSet":
        """Create a ViolationSet from a RuleCheckResult (rule_engine.py).

        Args:
            result: RuleCheckResult instance from rule_engine.py.

        Returns:
            ViolationSet instance.
        """
        violations = [
            Violation.from_rule_violation(rv) for rv in result.violations
        ]
        return cls(
            prescription_id=result.prescription_id,
            violations=violations,
            checked_at=result.checked_at,
        )

    def __len__(self) -> int:
        """Return number of violations."""
        return len(self.violations)

    def __iter__(self):
        """Iterate over violations."""
        return iter(self.violations)

    def __getitem__(self, index: int) -> Violation:
        """Get violation by index."""
        return self.violations[index]
