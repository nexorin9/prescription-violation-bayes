"""Medical insurance rule engine for prescription checking.

This module provides a comprehensive rule engine that loads medical insurance
rules from YAML configuration files and checks prescriptions against them.
It supports:
- Drug-drug interactions
- Dosage limits
- Route contraindications
- Diagnosis-drug contraindications
- Time window exclusions
"""

import yaml
import json
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field

from ..data.prescription_parser import Prescription, PrescriptionDrug
from ..data.rule_config_loader import (
    DrugInteractionRule,
    DosageLimitRule,
    Route禁忌Rule,
    DiagnosisDrug禁忌Rule,
    TimeWindowRule,
    RuleConfigLoader,
)


@dataclass
class RuleViolation:
    """Represents a single rule violation."""
    rule_id: str
    rule_type: str  # drug_interaction, dosage_limit, route_contraindication, etc.
    severity: str   # critical, high, medium, low
    description: str
    drug_codes: List[str] = field(default_factory=list)
    drug_names: List[str] = field(default_factory=list)
    diagnosis_codes: List[str] = field(default_factory=list)
    actual_value: Any = None
    expected_value: Any = None
    recommendation: str = ""


@dataclass
class RuleCheckResult:
    """Result of checking a prescription against all rules."""
    prescription_id: str
    violations: List[RuleViolation] = field(default_factory=list)
    checked_at: str = ""

    def has_violations(self) -> bool:
        return len(self.violations) > 0

    def get_critical_count(self) -> int:
        return sum(1 for v in self.violations if v.severity == 'critical')

    def get_high_count(self) -> int:
        return sum(1 for v in self.violations if v.severity == 'high')

    def to_dict(self) -> Dict[str, Any]:
        return {
            'prescription_id': self.prescription_id,
            'has_violations': self.has_violations(),
            'total_violations': len(self.violations),
            'critical_count': self.get_critical_count(),
            'high_count': self.get_high_count(),
            'violations': [
                {
                    'rule_id': v.rule_id,
                    'rule_type': v.rule_type,
                    'severity': v.severity,
                    'description': v.description,
                    'drug_codes': v.drug_codes,
                    'drug_names': v.drug_names,
                    'diagnosis_codes': v.diagnosis_codes,
                    'actual_value': v.actual_value,
                    'expected_value': v.expected_value,
                    'recommendation': v.recommendation,
                }
                for v in self.violations
            ]
        }


class RuleEngine:
    """Medical insurance rule engine for prescription validation.

    Loads rules from YAML configuration files and provides methods to check
    prescriptions for rule violations.
    """

    def __init__(self, config_dir: str = "config"):
        """Initialize the rule engine.

        Args:
            config_dir: Path to the directory containing YAML rule files.
        """
        self.config_dir = Path(config_dir)
        self.config_loader = RuleConfigLoader(str(self.config_dir))
        self._load_all_rules()

    def _load_all_rules(self) -> None:
        """Load all rule configurations from the config directory."""
        self.config_loader.load_all_rules()
        self._load_medical_rules()

    def _load_medical_rules(self) -> None:
        """Load rules from medical_rules.yaml into the rule structures."""
        medical_rules_path = self.config_dir / "medical_rules.yaml"
        if not medical_rules_path.exists():
            return

        with open(medical_rules_path, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f)

        # Load drug interactions
        rules = data.get('rules', [])
        for rule in rules:
            rule_type = rule.get('type', '')
            if rule_type == 'drug_interaction':
                self._add_drug_interaction_from_medical_rules(rule)
            elif rule_type == 'dosage_limit':
                self._add_dosage_limit_from_medical_rules(rule)
            elif rule_type == 'route_contraindication':
                self._add_route_contraindication_from_medical_rules(rule)
            elif rule_type == 'diagnosis_drug_contraindication':
                self._add_diagnosis_drug_contraindication_from_medical_rules(rule)
            elif rule_type == 'time_window_exclusion':
                self._add_time_window_exclusion_from_medical_rules(rule)

        # Load special populations and global settings
        self._load_special_populations(data)
        self._load_global_settings(data)

    def _add_drug_interaction_from_medical_rules(self, rule: Dict[str, Any]) -> None:
        """Add a drug interaction rule from medical_rules.yaml format."""
        drugs = rule.get('drugs', [])
        if len(drugs) < 2:
            return

        # drugs is a list like [["C09AA", "C09BA"], ["C09CA"]] meaning group互斥
        # We need to create pairwise interactions
        all_drugs = []
        for group in drugs:
            if isinstance(group, list):
                all_drugs.extend(group)
            elif isinstance(group, str):
                all_drugs.append(group)

        interaction_type = rule.get('interaction_type', '')
        recommendation = rule.get('recommendation', '')

        for i, code_a in enumerate(all_drugs):
            for code_b in all_drugs[i+1:]:
                interaction_rule = DrugInteractionRule(
                    rule_id=rule.get('id', ''),
                    drug_code_a=code_a,
                    drug_name_a='',
                    drug_code_b=code_b,
                    drug_name_b='',
                    severity=rule.get('severity', 'medium'),
                    description=rule.get('description', ''),
                    alternative_suggestion=recommendation
                )
                self.config_loader.drug_interactions.append(interaction_rule)

    def _add_dosage_limit_from_medical_rules(self, rule: Dict[str, Any]) -> None:
        """Add a dosage limit rule from medical_rules.yaml format."""
        dosage_rule = DosageLimitRule(
            rule_id=rule.get('id', ''),
            drug_code=rule.get('drug_code', ''),
            drug_name=rule.get('drug_name', ''),
            max_dosage_per_day=float(rule.get('max_daily_dose', 9999)),
            unit=rule.get('unit', ''),
            severity=rule.get('severity', 'medium'),
            patient_type=None,
            description=rule.get('description', ''),
            exception_conditions=None
        )
        self.config_loader.dosage_limits.append(dosage_rule)

    def _add_route_contraindication_from_medical_rules(self, rule: Dict[str, Any]) -> None:
        """Add a route contraindication rule from medical_rules.yaml format."""
        route_rule = Route禁忌Rule(
            rule_id=rule.get('id', ''),
            drug_code=rule.get('drug_code', ''),
            drug_name=rule.get('drug_name', ''),
            prohibited_routes=rule.get('forbidden_routes', []),
            severity=rule.get('severity', 'critical'),
            allowed_routes=rule.get('allowed_routes', []),
            description=rule.get('description', '')
        )
        self.config_loader.route_禁忌s.append(route_rule)

    def _add_diagnosis_drug_contraindication_from_medical_rules(self, rule: Dict[str, Any]) -> None:
        """Add a diagnosis-drug contraindication rule from medical_rules.yaml format."""
        forbidden_drugs = rule.get('forbidden_drugs', [])
        for fd in forbidden_drugs:
            diag_drug_rule = DiagnosisDrug禁忌Rule(
                rule_id=rule.get('id', ''),
                diagnosis_code=rule.get('diagnosis_codes', [''])[0] if rule.get('diagnosis_codes') else '',
                diagnosis_name=rule.get('diagnosis_names', [''])[0] if rule.get('diagnosis_names') else '',
                drug_code=fd.get('drug_code', ''),
                drug_name=fd.get('drug_name', ''),
                severity=rule.get('severity', 'critical'),
                description=rule.get('description', ''),
                alternative_suggestion=rule.get('recommendation', '')
            )
            self.config_loader.diagnosis_drug_禁忌s.append(diag_drug_rule)

    def _add_time_window_exclusion_from_medical_rules(self, rule: Dict[str, Any]) -> None:
        """Add a time window exclusion rule from medical_rules.yaml format."""
        time_window_rule = TimeWindowRule(
            rule_id=rule.get('id', ''),
            drug_code=rule.get('drug_category', ''),
            drug_name='',
            min_interval_hours=int(rule.get('min_interval_hours', 0)),
            severity=rule.get('severity', 'medium'),
            max_doses_per_day=rule.get('max_daily_doses'),
            description=rule.get('description', '')
        )
        self.config_loader.time_window_rules.append(time_window_rule)

    def _load_special_populations(self, data: Dict[str, Any]) -> None:
        """Load special population rules."""
        self.special_populations = data.get('special_populations', {})

    def _load_global_settings(self, data: Dict[str, Any]) -> None:
        """Load global settings."""
        self.global_settings = data.get('global', {})

    # ---- Public Check Methods ----

    def check_drug_interaction(self, prescription: Prescription) -> List[RuleViolation]:
        """Check for drug-drug interaction violations.

        Args:
            prescription: The prescription to check.

        Returns:
            List of rule violations found.
        """
        violations = []
        drug_codes = prescription.get_drug_codes()

        for i, code_a in enumerate(drug_codes):
            for code_b in drug_codes[i+1:]:
                interaction = self.config_loader.get_drug_interaction(code_a, code_b)
                if interaction:
                    # Find drug names
                    drug_names = []
                    for drug in prescription.drugs:
                        if drug.drug_code in (code_a, code_b):
                            drug_names.append(drug.drug_name)

                    violation = RuleViolation(
                        rule_id=interaction.rule_id,
                        rule_type='drug_interaction',
                        severity=interaction.severity,
                        description=interaction.description,
                        drug_codes=[code_a, code_b],
                        drug_names=drug_names,
                        recommendation=interaction.alternative_suggestion or ''
                    )
                    violations.append(violation)
        return violations

    def check_dosage_limit(self, prescription: Prescription) -> List[RuleViolation]:
        """Check for dosage limit violations.

        Args:
            prescription: The prescription to check.

        Returns:
            List of rule violations found.
        """
        violations = []

        for drug in prescription.drugs:
            dosage_limit = self.config_loader.get_dosage_limit(
                drug.drug_code, prescription.patient_type
            )
            if dosage_limit:
                total_dosage = prescription.get_total_dosage(drug.drug_code)
                if total_dosage > dosage_limit.max_dosage_per_day:
                    violation = RuleViolation(
                        rule_id=dosage_limit.rule_id,
                        rule_type='dosage_limit',
                        severity=dosage_limit.severity,
                        description=f"{drug.drug_name} 日剂量{total_dosage}{drug.unit}超过限制{dosage_limit.max_dosage_per_day}{dosage_limit.unit}",
                        drug_codes=[drug.drug_code],
                        drug_names=[drug.drug_name],
                        actual_value=f"{total_dosage}{drug.unit}",
                        expected_value=f"不超过{dosage_limit.max_dosage_per_day}{dosage_limit.unit}",
                        recommendation=dosage_limit.description or ''
                    )
                    violations.append(violation)
        return violations

    def check_route_contraindication(self, prescription: Prescription) -> List[RuleViolation]:
        """Check for route contraindication violations.

        Args:
            prescription: The prescription to check.

        Returns:
            List of rule violations found.
        """
        violations = []

        for drug in prescription.drugs:
            route_禁忌 = self.config_loader.get_route_禁忌(drug.drug_code, drug.route)
            if route_禁忌:
                violation = RuleViolation(
                    rule_id=route_禁忌.rule_id,
                    rule_type='route_contraindication',
                    severity=route_禁忌.severity,
                    description=f"{drug.drug_name} 禁止使用{drug.route}途径",
                    drug_codes=[drug.drug_code],
                    drug_names=[drug.drug_name],
                    actual_value=drug.route,
                    expected_value=f"允许: {', '.join(route_禁忌.allowed_routes) if route_禁忌.allowed_routes else '仅限皮下/肌肉注射'}",
                    recommendation=route_禁忌.description
                )
                violations.append(violation)
        return violations

    def check_diagnosis_drug_contraindication(self, prescription: Prescription) -> List[RuleViolation]:
        """Check for diagnosis-drug contraindication violations.

        Args:
            prescription: The prescription to check.

        Returns:
            List of rule violations found.
        """
        violations = []

        for diag_code in prescription.diagnosis_codes:
            for drug in prescription.drugs:
                contra = self.config_loader.get_diagnosis_drug_禁忌(diag_code, drug.drug_code)
                if contra:
                    # Find diagnosis name
                    diag_name = ''
                    if diag_code in prescription.diagnosis_codes:
                        idx = prescription.diagnosis_codes.index(diag_code)
                        if idx < len(prescription.diagnosis_names):
                            diag_name = prescription.diagnosis_names[idx]

                    violation = RuleViolation(
                        rule_id=contra.rule_id,
                        rule_type='diagnosis_drug_contraindication',
                        severity=contra.severity,
                        description=f"诊断{diag_name}({diag_code})禁止使用{drug.drug_name}",
                        drug_codes=[drug.drug_code],
                        drug_names=[drug.drug_name],
                        diagnosis_codes=[diag_code],
                        recommendation=contra.alternative_suggestion or ''
                    )
                    violations.append(violation)
        return violations

    def check_time_window(self, prescription: Prescription) -> List[RuleViolation]:
        """Check for time window exclusion violations.

        Args:
            prescription: The prescription to check.

        Returns:
            List of rule violations found.
        """
        violations = []

        for drug in prescription.drugs:
            time_window = self.config_loader.get_time_window_rule(drug.drug_code)
            if time_window:
                # Check max doses per day
                if time_window.max_doses_per_day:
                    # Count occurrences of this drug
                    same_drug_count = sum(
                        1 for d in prescription.drugs if d.drug_code == drug.drug_code
                    )
                    if same_drug_count > time_window.max_doses_per_day:
                        violation = RuleViolation(
                            rule_id=time_window.rule_id,
                            rule_type='time_window_exclusion',
                            severity=time_window.severity,
                            description=f"{drug.drug_name} 24小时内给药{time_window.max_doses_per_day}次",
                            drug_codes=[drug.drug_code],
                            drug_names=[drug.drug_name],
                            actual_value=f"{same_drug_count}次",
                            expected_value=f"不超过{time_window.max_doses_per_day}次",
                            recommendation=time_window.description
                        )
                        violations.append(violation)
        return violations

    def check_all(self, prescription: Prescription) -> RuleCheckResult:
        """Run all rule checks on a prescription.

        Args:
            prescription: The prescription to check.

        Returns:
            RuleCheckResult containing all violations found.
        """
        result = RuleCheckResult(prescription_id=prescription.prescription_id)

        # Run all checks
        result.violations.extend(self.check_drug_interaction(prescription))
        result.violations.extend(self.check_dosage_limit(prescription))
        result.violations.extend(self.check_route_contraindication(prescription))
        result.violations.extend(self.check_diagnosis_drug_contraindication(prescription))
        result.violations.extend(self.check_time_window(prescription))

        return result

    def get_rule_summary(self) -> Dict[str, int]:
        """Get a summary of loaded rules.

        Returns:
            Dictionary with counts of each rule type.
        """
        return {
            'drug_interactions': len(self.config_loader.drug_interactions),
            'dosage_limits': len(self.config_loader.dosage_limits),
            'route_contraindications': len(self.config_loader.route_禁忌s),
            'diagnosis_drug_contraindications': len(self.config_loader.diagnosis_drug_禁忌s),
            'time_window_rules': len(self.config_loader.time_window_rules),
        }
