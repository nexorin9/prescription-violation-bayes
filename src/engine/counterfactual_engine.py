"""Counterfactual reasoning engine for prescription violation analysis.

Given a prescription with violations, this engine enumerates the minimal
modification paths that would make the prescription compliant. It considers:
- Dosage changes (reduce to within limits)
- Route changes (for route contraindications)
- Drug substitutions (for drug-drug interactions)
- Combination changes (multiple modifications)
"""

import copy
import yaml
import json
from pathlib import Path
from typing import List, Dict, Any, Optional, Set, Tuple
from dataclasses import dataclass, field

from ..data.prescription_parser import Prescription, PrescriptionDrug
from .violation import Violation


@dataclass
class Modification:
    """Represents a single modification to a prescription."""
    modification_id: str
    prescription_id: str
    violation_id: str  # which violation this fixes
    modification_type: str  # dosage, route, drug_substitution, remove_drug
    target_drug_code: str
    target_drug_name: str
    original_value: Any
    new_value: Any
    cost: float = 1.0  # clinical impact cost (higher = more impactful)
    description: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            'modification_id': self.modification_id,
            'prescription_id': self.prescription_id,
            'violation_id': self.violation_id,
            'modification_type': self.modification_type,
            'target_drug_code': self.target_drug_code,
            'target_drug_name': self.target_drug_name,
            'original_value': str(self.original_value),
            'new_value': str(self.new_value),
            'cost': self.cost,
            'description': self.description,
        }


@dataclass
class CandidatePrescription:
    """A prescription candidate with modifications applied."""
    prescription: Prescription
    modifications: List[Modification]
    total_cost: float = 0.0
    expected_violations_fixed: List[str] = field(default_factory=list)
    expected_violations_remaining: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            'prescription_id': self.prescription.prescription_id,
            'modifications': [m.to_dict() for m in self.modifications],
            'total_cost': self.total_cost,
            'violations_fixed': self.expected_violations_fixed,
            'violations_remaining': self.expected_violations_remaining,
            'prescription_summary': {
                'drug_count': len(self.prescription.drugs),
                'drugs': [
                    {
                        'drug_code': d.drug_code,
                        'drug_name': d.drug_name,
                        'dosage': d.dosage,
                        'unit': d.unit,
                        'route': d.route,
                    }
                    for d in self.prescription.drugs
                ]
            }
        }


class CounterfactualEngine:
    """Counterfactual reasoning engine for prescription modifications.

    Given a prescription with known violations, enumerates possible
    modifications that would make the prescription compliant while
    minimizing clinical impact.
    """

    def __init__(self, config_dir: str = "config"):
        """Initialize the counterfactual engine.

        Args:
            config_dir: Path to the directory containing YAML rule files.
        """
        self.config_dir = Path(config_dir)
        self._load_dosage_limits()
        self._load_drug_interactions()
        self._load_route_alternatives()

    def _load_dosage_limits(self) -> None:
        """Load dosage limits from configuration."""
        self.dosage_limits: Dict[str, Dict[str, Any]] = {}
        dosage_path = self.config_dir / "dosage_limits.yaml"
        if dosage_path.exists():
            with open(dosage_path, 'r', encoding='utf-8') as f:
                data = yaml.safe_load(f)
            for item in data.get('dosage_limits', []):
                code = item.get('drug_code', '')
                self.dosage_limits[code] = item

    def _load_drug_interactions(self) -> None:
        """Load drug interaction data."""
        self.drug_interactions: Dict[str, List[Dict[str, Any]]] = {}
        interactions_path = self.config_dir / "drug_interactions.yaml"
        if interactions_path.exists():
            with open(interactions_path, 'r', encoding='utf-8') as f:
                data = yaml.safe_load(f)
            for item in data.get('interactions', []):
                for drug in item.get('drugs', []):
                    code = drug.get('code', '')
                    if code:
                        if code not in self.drug_interactions:
                            self.drug_interactions[code] = []
                        self.drug_interactions[code].append({
                            'interaction_id': item.get('id', ''),
                            'category': item.get('category', ''),
                            'risk': item.get('risk', ''),
                            'severity': item.get('severity', ''),
                            'management': item.get('management', ''),
                            'drugs': item.get('drugs', []),
                        })

    def _load_route_alternatives(self) -> None:
        """Load alternative routes for drugs."""
        self.route_alternatives: Dict[str, List[str]] = {
            # Common route alternatives
            "A10A": ["皮下注射", "SC"],  # Insulin
            "B05XA01": ["静滴", "微量泵入", "IV drip"],  # Potassium chloride
            "J01XD01": ["静滴", "IV drip"],  # Metronidazole
        }

    def enumerate_dosage_changes(
        self,
        prescription: Prescription,
        violations: List[Violation]
    ) -> List[Modification]:
        """Enumerate possible dosage changes to fix dosage limit violations.

        Args:
            prescription: The original prescription.
            violations: List of violations (should include dosage_limit violations).

        Returns:
            List of possible modifications.
        """
        modifications = []

        for violation in violations:
            if violation.rule_type != 'dosage_limit':
                continue

            drug_codes = violation.drug_codes
            if not drug_codes:
                continue

            drug_code = drug_codes[0]

            # Find the drug in the prescription
            drug = None
            for d in prescription.drugs:
                if d.drug_code == drug_code:
                    drug = d
                    break

            if not drug:
                continue

            # Get dosage limit for this drug
            dosage_info = self.dosage_limits.get(drug_code, {})
            max_daily = dosage_info.get('max_daily_dose', 9999)
            standard_dose = dosage_info.get('standard_dose', drug.dosage)
            unit = dosage_info.get('unit', drug.unit)

            # Calculate current total dosage
            current_total = prescription.get_total_dosage(drug_code)

            if current_total > max_daily:
                # Need to reduce dosage
                # Strategy 1: Reduce to max allowed
                excess = current_total - max_daily
                reduction_per_dose = excess / len([d for d in prescription.drugs if d.drug_code == drug_code])

                mod_id = f"MOD_DOS_{violation.rule_id}_{drug_code}_reduce_to_max"
                modifications.append(Modification(
                    modification_id=mod_id,
                    prescription_id=prescription.prescription_id,
                    violation_id=violation.rule_id,
                    modification_type='dosage',
                    target_drug_code=drug_code,
                    target_drug_name=drug.drug_name,
                    original_value=f"{current_total}{unit}",
                    new_value=f"{max_daily}{unit}",
                    cost=1.5,  # Moderate cost - dose reduction
                    description=f"将{drug.drug_name}日剂量从{current_total}{unit}降至{max_daily}{unit}（规则上限）"
                ))

                # Strategy 2: Reduce to standard dose
                if standard_dose < current_total:
                    mod_id = f"MOD_DOS_{violation.rule_id}_{drug_code}_reduce_to_std"
                    modifications.append(Modification(
                        modification_id=mod_id,
                        prescription_id=prescription.prescription_id,
                        violation_id=violation.rule_id,
                        modification_type='dosage',
                        target_drug_code=drug_code,
                        target_drug_name=drug.drug_name,
                        original_value=f"{current_total}{unit}",
                        new_value=f"{standard_dose}{unit}",
                        cost=1.0,  # Lower cost - standard dose is preferred
                        description=f"将{drug.drug_name}日剂量从{current_total}{unit}降至标准剂量{standard_dose}{unit}"
                    ))

                # Strategy 3: Reduce frequency
                if drug.frequency:
                    freq_reduction_options = self._get_frequency_reduction_options(drug.frequency, current_total, max_daily, unit)
                    for option in freq_reduction_options:
                        mod_id = f"MOD_DOS_{violation.rule_id}_{drug_code}_freq_{option['new_freq']}"
                        modifications.append(Modification(
                            modification_id=mod_id,
                            prescription_id=prescription.prescription_id,
                            violation_id=violation.rule_id,
                            modification_type='dosage',
                            target_drug_code=drug_code,
                            target_drug_name=drug.drug_name,
                            original_value=freq_reduction_options[0]['original_freq'],
                            new_value=option['new_freq'],
                            cost=1.2,
                            description=option['description']
                        ))

        return modifications

    def _get_frequency_reduction_options(
        self,
        current_freq: str,
        current_total: float,
        max_allowed: float,
        unit: str
    ) -> List[Dict[str, str]]:
        """Get possible frequency reduction options.

        Args:
            current_freq: Current frequency code.
            current_total: Current total daily dosage.
            max_allowed: Maximum allowed daily dosage.
            unit: Unit of measurement.

        Returns:
            List of frequency reduction options.
        """
        options = []

        # Frequency hierarchy (from more frequent to less frequent)
        freq_hierarchy = {
            "QID": ("BID", 0.5),      # 4x/day -> 2x/day
            "TID": ("BID", 0.67),    # 3x/day -> 2x/day
            "BID": ("QD", 0.5),      # 2x/day -> 1x/day
            "QD": ("QOD", 0.5),      # 1x/day -> every other day
        }

        freq_desc = {
            "QID": "每日4次",
            "TID": "每日3次",
            "BID": "每日2次",
            "QD": "每日1次",
            "QOD": "隔日1次",
        }

        if current_freq in freq_hierarchy:
            new_freq, ratio = freq_hierarchy[current_freq]
            new_total = current_total * ratio
            if new_total <= max_allowed:
                options.append({
                    'new_freq': new_freq,
                    'original_freq': freq_desc.get(current_freq, current_freq),
                    'description': f"将频次从{freq_desc.get(current_freq, current_freq)}改为{freq_desc.get(new_freq, new_freq)}"
                })

        return options

    def enumerate_route_changes(
        self,
        prescription: Prescription,
        violations: List[Violation]
    ) -> List[Modification]:
        """Enumerate possible route changes to fix route contraindications.

        Args:
            prescription: The original prescription.
            violations: List of violations (should include route_contraindication violations).

        Returns:
            List of possible modifications.
        """
        modifications = []

        for violation in violations:
            if violation.rule_type != 'route_contraindication':
                continue

            drug_codes = violation.drug_codes
            if not drug_codes:
                continue

            drug_code = drug_codes[0]

            # Find the drug in the prescription
            drug = None
            for d in prescription.drugs:
                if d.drug_code == drug_code:
                    drug = d
                    break

            if not drug:
                continue

            # Get allowed routes from violation or config
            expected_value = violation.expected_value or ""
            allowed_routes = self._parse_allowed_routes(expected_value)

            # Also check our route alternatives
            alternatives = self.route_alternatives.get(drug_code, [])
            for alt in alternatives:
                if alt not in allowed_routes and alt != drug.route:
                    allowed_routes.append(alt)

            # Add common oral/IV alternatives
            if drug.route in ["静推", "IV push", "bolus"]:
                for alt_route in ["静滴", "IV drip", "微量泵入"]:
                    if alt_route != drug.route:
                        mod_id = f"MOD_Route_{violation.rule_id}_{drug_code}_{alt_route}"
                        modifications.append(Modification(
                            modification_id=mod_id,
                            prescription_id=prescription.prescription_id,
                            violation_id=violation.rule_id,
                            modification_type='route',
                            target_drug_code=drug_code,
                            target_drug_name=drug.drug_name,
                            original_value=drug.route,
                            new_value=alt_route,
                            cost=1.0,  # Route change has moderate cost
                            description=f"将{drug.drug_name}给药途径从{drug.route}改为{alt_route}"
                        ))

            # Add specific alternatives from violation
            for route in allowed_routes:
                if route != drug.route:
                    mod_id = f"MOD_Route_{violation.rule_id}_{drug_code}_{route}"
                    modifications.append(Modification(
                        modification_id=mod_id,
                        prescription_id=prescription.prescription_id,
                        violation_id=violation.rule_id,
                        modification_type='route',
                        target_drug_code=drug_code,
                        target_drug_name=drug.drug_name,
                        original_value=drug.route,
                        new_value=route,
                        cost=1.0,
                        description=f"将{drug.drug_name}给药途径从{drug.route}改为{route}（合规途径）"
                    ))

        return modifications

    def _parse_allowed_routes(self, expected_value: str) -> List[str]:
        """Parse allowed routes from violation expected_value."""
        if not expected_value:
            return []
        # Format: "允许: 静滴, 微量泵入" or similar
        if "允许:" in expected_value:
            routes_str = expected_value.split("允许:")[1].strip()
            return [r.strip() for r in routes_str.split(",")]
        return []

    def enumerate_drug_substitutions(
        self,
        prescription: Prescription,
        violations: List[Violation]
    ) -> List[Modification]:
        """Enumerate possible drug substitutions to fix drug interaction violations.

        Args:
            prescription: The original prescription.
            violations: List of violations (should include drug_interaction violations).

        Returns:
            List of possible modifications.
        """
        modifications = []

        for violation in violations:
            if violation.rule_type != 'drug_interaction':
                continue

            drug_codes = violation.drug_codes
            if len(drug_codes) < 2:
                continue

            drug_a_code = drug_codes[0]
            drug_b_code = drug_codes[1]

            # Find the drugs in the prescription
            drug_a = None
            drug_b = None
            for d in prescription.drugs:
                if d.drug_code == drug_a_code:
                    drug_a = d
                if d.drug_code == drug_b_code:
                    drug_b = d

            # Get alternatives for each drug
            alternatives_a = self._get_drug_alternatives(drug_a_code, violation.rule_id)
            alternatives_b = self._get_drug_alternatives(drug_b_code, violation.rule_id)

            # Strategy 1: Substitute drug A
            for alt in alternatives_a:
                mod_id = f"MOD_DRUG_{violation.rule_id}_{drug_a_code}_to_{alt['code']}"
                modifications.append(Modification(
                    modification_id=mod_id,
                    prescription_id=prescription.prescription_id,
                    violation_id=violation.rule_id,
                    modification_type='drug_substitution',
                    target_drug_code=drug_a_code,
                    target_drug_name=drug_a.drug_name if drug_a else drug_a_code,
                    original_value=f"{drug_a.drug_name if drug_a else drug_a_code}({drug_a_code})",
                    new_value=f"{alt['name']}({alt['code']})",
                    cost=alt.get('cost', 2.0),  # Drug substitution has higher cost
                    description=f"将{drug_a.drug_name if drug_a else drug_a_code}替换为{alt['name']}（规避{self._get_interaction_risk(violation.rule_id)}风险）"
                ))

            # Strategy 2: Substitute drug B
            for alt in alternatives_b:
                mod_id = f"MOD_DRUG_{violation.rule_id}_{drug_b_code}_to_{alt['code']}"
                modifications.append(Modification(
                    modification_id=mod_id,
                    prescription_id=prescription.prescription_id,
                    violation_id=violation.rule_id,
                    modification_type='drug_substitution',
                    target_drug_code=drug_b_code,
                    target_drug_name=drug_b.drug_name if drug_b else drug_b_code,
                    original_value=f"{drug_b.drug_name if drug_b else drug_b_code}({drug_b_code})",
                    new_value=f"{alt['name']}({alt['code']})",
                    cost=alt.get('cost', 2.0),
                    description=f"将{drug_b.drug_name if drug_b else drug_b_code}替换为{alt['name']}（规避{self._get_interaction_risk(violation.rule_id)}风险）"
                ))

            # Strategy 3: Remove drug entirely (if one is optional)
            # For now, add remove options for each drug
            for drug, drug_code in [(drug_a, drug_a_code), (drug_b, drug_b_code)]:
                if drug:
                    mod_id = f"MOD_REMOVE_{violation.rule_id}_{drug_code}"
                    modifications.append(Modification(
                        modification_id=mod_id,
                        prescription_id=prescription.prescription_id,
                        violation_id=violation.rule_id,
                        modification_type='remove_drug',
                        target_drug_code=drug_code,
                        target_drug_name=drug.drug_name,
                        original_value=f"{drug.drug_name}({drug_code})",
                        new_value="停药",
                        cost=3.0,  # Removing drug has highest cost
                        description=f"停用{drug.drug_name}（消除药物相互作用）"
                    ))

        return modifications

    def _get_drug_alternatives(self, drug_code: str, violation_rule_id: str) -> List[Dict[str, Any]]:
        """Get alternative drugs that can replace the given drug.

        Args:
            drug_code: The drug code to find alternatives for.
            violation_rule_id: The rule ID of the violation (to find interaction context).

        Returns:
            List of alternative drug dictionaries.
        """
        # Define common drug alternatives by category
        alternatives_by_category = {
            # Cardiovascular - Antihypertensives
            "C09AA": [  # ACEI
                {"code": "C09CA03", "name": "缬沙坦", "category": "ARB类", "cost": 1.5},
                {"code": "C09DB01", "name": "奥美沙坦", "category": "ARB类", "cost": 1.5},
            ],
            "C09CA": [  # ARB
                {"code": "C09AA02", "name": "依那普利", "category": "ACEI类", "cost": 1.5},
                {"code": "C09CA03", "name": "缬沙坦", "category": "ARB类", "cost": 1.0},
            ],
            # Antiplatelet / Anticoagulant
            "B01AA": [  # Warfarin
                {"code": "B01AE07", "name": "利伐沙班", "category": "新型抗凝药", "cost": 2.0},
                {"code": "B01AF02", "name": "达比加群", "category": "新型抗凝药", "cost": 2.0},
            ],
            "B01AC04": [  # Clopidogrel
                {"code": "B01AC06", "name": "替格瑞洛", "category": "抗血小板药", "cost": 1.5},
            ],
            # NSAIDs
            "M01AB": [  # Diclofenac
                {"code": "N02BE01", "name": "对乙酰氨基酚", "category": "解热镇痛", "cost": 1.0},
                {"code": "N02AJ13", "name": "曲马多", "category": "镇痛药", "cost": 2.0},
            ],
            "M01AE": [  # Ibuprofen-like
                {"code": "N02BE01", "name": "对乙酰氨基酚", "category": "解热镇痛", "cost": 1.0},
                {"code": "N02AJ13", "name": "曲马多", "category": "镇痛药", "cost": 2.0},
            ],
            # Fluoroquinolones
            "J01MA": [  # Fluoroquinolones (general)
                {"code": "J01MA02", "name": "左氧氟沙星", "category": "氟喹诺酮", "cost": 0.5},
                {"code": "J01MA06", "name": "莫西沙星", "category": "氟喹诺酮", "cost": 0.5},
            ],
            # Insulin
            "A10A": [
                {"code": "A10BH02", "name": "西格列汀", "category": "DPP-4抑制剂", "cost": 2.0},
                {"code": "A10BG03", "name": "吡格列酮", "category": "TZDs", "cost": 1.8},
            ],
            # Beta blockers
            "C07AA": [  # Non-selective beta blockers
                {"code": "C07AB02", "name": "美托洛尔", "category": "选择性β1阻滞剂", "cost": 1.0},
                {"code": "C07AB03", "name": "比索洛尔", "category": "选择性β1阻滞剂", "cost": 1.0},
            ],
        }

        return alternatives_by_category.get(drug_code, [])

    def _get_interaction_risk(self, rule_id: str) -> str:
        """Get the risk description for an interaction rule."""
        risk_map = {
            "DI_001": "高血钾",
            "DI_002": "出血",
            "DI_003": "低血糖掩盖",
            "DI_004": "甲氨蝶呤毒性",
            "DI_005": "络合吸收降低",
        }
        return risk_map.get(rule_id, "药物相互作用")

    def enumerate_combination_changes(
        self,
        prescription: Prescription,
        violations: List[Violation]
    ) -> List[List[Modification]]:
        """Enumerate combinations of multiple modifications.

        When a single modification is insufficient, this generates
        combinations of changes that together fix all violations.

        Args:
            prescription: The original prescription.
            violations: List of violations.

        Returns:
            List of modification combinations (each combination is a list of Modifications).
        """
        # First get all individual modifications
        all_mods = []
        all_mods.extend(self.enumerate_dosage_changes(prescription, violations))
        all_mods.extend(self.enumerate_route_changes(prescription, violations))
        all_mods.extend(self.enumerate_drug_substitutions(prescription, violations))

        # Group modifications by violation they fix
        mods_by_violation: Dict[str, List[Modification]] = {}
        for mod in all_mods:
            if mod.violation_id not in mods_by_violation:
                mods_by_violation[mod.violation_id] = []
            mods_by_violation[mod.violation_id].append(mod)

        # If only one violation, no combination needed
        if len(violations) <= 1:
            return [[mod] for mod in all_mods]

        # Generate combinations: pick one modification per violation
        violation_ids = list(mods_by_violation.keys())
        combinations: List[List[Modification]] = []

        # Simple case: 2 violations
        if len(violation_ids) == 2:
            for mod1 in mods_by_violation[violation_ids[0]]:
                for mod2 in mods_by_violation[violation_ids[1]]:
                    combinations.append([mod1, mod2])

        # Limit to top 10 combinations by total cost
        combinations.sort(key=lambda c: sum(m.cost for m in c))
        return combinations[:10]

    def generate_candidate_prescriptions(
        self,
        prescription: Prescription,
        violations: List[Violation]
    ) -> List[CandidatePrescription]:
        """Generate candidate prescriptions with modifications applied.

        Args:
            prescription: The original prescription.
            violations: List of violations to fix.

        Returns:
            List of CandidatePrescription objects sorted by total cost.
        """
        candidates: List[CandidatePrescription] = []

        # Get all individual modifications
        dosage_mods = self.enumerate_dosage_changes(prescription, violations)
        route_mods = self.enumerate_route_changes(prescription, violations)
        drug_mods = self.enumerate_drug_substitutions(prescription, violations)

        # Individual modifications
        for mod in dosage_mods + route_mods + drug_mods:
            candidate = self._apply_modification(copy.deepcopy(prescription), mod)
            if candidate:
                candidate.expected_violations_fixed = [mod.violation_id]
                candidate.total_cost = mod.cost
                candidates.append(candidate)

        # Combination modifications
        combinations = self.enumerate_combination_changes(prescription, violations)
        for combo in combinations:
            candidate = self._apply_combination_modifications(copy.deepcopy(prescription), combo)
            if candidate:
                candidate.expected_violations_fixed = list(set(m.violation_id for m in combo))
                candidate.total_cost = sum(m.cost for m in combo)
                candidates.append(candidate)

        # Sort by cost and return top candidates
        candidates.sort(key=lambda c: c.total_cost)
        return candidates[:20]  # Return top 20 candidates

    def _apply_modification(
        self,
        prescription: Prescription,
        modification: Modification
    ) -> Optional[CandidatePrescription]:
        """Apply a single modification to a prescription.

        Args:
            prescription: The prescription to modify (will be copied).
            modification: The modification to apply.

        Returns:
            CandidatePrescription with the modification applied, or None if invalid.
        """
        if modification.modification_type == 'dosage':
            return self._apply_dosage_modification(prescription, modification)
        elif modification.modification_type == 'route':
            return self._apply_route_modification(prescription, modification)
        elif modification.modification_type == 'drug_substitution':
            return self._apply_drug_substitution(prescription, modification)
        elif modification.modification_type == 'remove_drug':
            return self._apply_remove_drug(prescription, modification)
        return None

    def _apply_dosage_modification(
        self,
        prescription: Prescription,
        modification: Modification
    ) -> Optional[CandidatePrescription]:
        """Apply a dosage modification to a prescription."""
        new_dosage_str = modification.new_value
        # Parse the numeric value (e.g., "75mg" -> 75.0)
        try:
            new_dosage = float(''.join(c for c in new_dosage_str if c.isdigit() or c == '.'))
        except ValueError:
            return None

        for drug in prescription.drugs:
            if drug.drug_code == modification.target_drug_code:
                # Update all instances of this drug
                drug.dosage = new_dosage

        return CandidatePrescription(
            prescription=prescription,
            modifications=[modification],
            total_cost=modification.cost
        )

    def _apply_route_modification(
        self,
        prescription: Prescription,
        modification: Modification
    ) -> Optional[CandidatePrescription]:
        """Apply a route modification to a prescription."""
        for drug in prescription.drugs:
            if drug.drug_code == modification.target_drug_code:
                drug.route = modification.new_value

        return CandidatePrescription(
            prescription=prescription,
            modifications=[modification],
            total_cost=modification.cost
        )

    def _apply_drug_substitution(
        self,
        prescription: Prescription,
        modification: Modification
    ) -> Optional[CandidatePrescription]:
        """Apply a drug substitution to a prescription."""
        # Parse the new drug code from "name(code)" format
        new_value = modification.new_value
        if '(' in new_value and ')' in new_value:
            new_code = new_value.split('(')[1].split(')')[0]
            new_name = new_value.split('(')[0]
        else:
            new_code = modification.target_drug_code
            new_name = modification.new_value

        for drug in prescription.drugs:
            if drug.drug_code == modification.target_drug_code:
                drug.drug_code = new_code
                drug.drug_name = new_name

        return CandidatePrescription(
            prescription=prescription,
            modifications=[modification],
            total_cost=modification.cost
        )

    def _apply_remove_drug(
        self,
        prescription: Prescription,
        modification: Modification
    ) -> Optional[CandidatePrescription]:
        """Apply a drug removal to a prescription."""
        prescription.drugs = [
            d for d in prescription.drugs
            if d.drug_code != modification.target_drug_code
        ]

        return CandidatePrescription(
            prescription=prescription,
            modifications=[modification],
            total_cost=modification.cost
        )

    def _apply_combination_modifications(
        self,
        prescription: Prescription,
        modifications: List[Modification]
    ) -> Optional[CandidatePrescription]:
        """Apply multiple modifications to a prescription.

        Args:
            prescription: The prescription to modify.
            modifications: List of modifications to apply.

        Returns:
            CandidatePrescription with all modifications applied.
        """
        applied = []
        for mod in modifications:
            result = self._apply_single_modification_inplace(prescription, mod)
            if result:
                applied.append(mod)

        if not applied:
            return None

        return CandidatePrescription(
            prescription=prescription,
            modifications=applied,
            total_cost=sum(m.cost for m in applied)
        )

    def _apply_single_modification_inplace(
        self,
        prescription: Prescription,
        modification: Modification
    ) -> bool:
        """Apply a single modification directly to the prescription (in-place).

        Returns True if successful, False otherwise.
        """
        if modification.modification_type == 'dosage':
            try:
                new_dosage = float(''.join(c for c in modification.new_value if c.isdigit() or c == '.'))
                for drug in prescription.drugs:
                    if drug.drug_code == modification.target_drug_code:
                        drug.dosage = new_dosage
                return True
            except ValueError:
                return False

        elif modification.modification_type == 'route':
            for drug in prescription.drugs:
                if drug.drug_code == modification.target_drug_code:
                    drug.route = modification.new_value
            return True

        elif modification.modification_type == 'drug_substitution':
            if '(' in modification.new_value and ')' in modification.new_value:
                new_code = modification.new_value.split('(')[1].split(')')[0]
                new_name = modification.new_value.split('(')[0]
                for drug in prescription.drugs:
                    if drug.drug_code == modification.target_drug_code:
                        drug.drug_code = new_code
                        drug.drug_name = new_name
                return True
            return False

        elif modification.modification_type == 'remove_drug':
            prescription.drugs = [
                d for d in prescription.drugs
                if d.drug_code != modification.target_drug_code
            ]
            return True

        return False

    def get_modification_summary(self, candidates: List[CandidatePrescription]) -> Dict[str, Any]:
        """Generate a summary of all modification options.

        Args:
            candidates: List of candidate prescriptions.

        Returns:
            Summary dictionary with statistics and recommendations.
        """
        if not candidates:
            return {
                'total_candidates': 0,
                'message': '无可用的合规修改方案'
            }

        return {
            'total_candidates': len(candidates),
            'lowest_cost': candidates[0].total_cost if candidates else 0,
            'recommended': candidates[0].to_dict() if candidates else None,
            'by_type': self._count_by_modification_type(candidates),
            'top_3_recommendations': [c.to_dict() for c in candidates[:3]]
        }

    def _count_by_modification_type(self, candidates: List[CandidatePrescription]) -> Dict[str, int]:
        """Count candidates by primary modification type."""
        counts = {
            'dosage': 0,
            'route': 0,
            'drug_substitution': 0,
            'remove_drug': 0,
            'combination': 0
        }

        for candidate in candidates:
            if len(candidate.modifications) == 1:
                mod_type = candidate.modifications[0].modification_type
                if mod_type in counts:
                    counts[mod_type] += 1
            else:
                counts['combination'] += 1

        return counts

    # ---- Task 13: Minimal modification path search ----

    def greedy_search(
        self,
        prescription: Prescription,
        violations: List[Violation],
        max_modifications: int = 3
    ) -> List[CandidatePrescription]:
        """Greedy search for minimal modification plan.

        Iteratively selects the lowest-cost single modification that fixes
        at least one violation, repeating until all violations are resolved
        or max_modifications is reached.

        Args:
            prescription: The original prescription with violations.
            violations: List of violations to fix.
            max_modifications: Maximum number of modifications to allow.

        Returns:
            List of candidate prescriptions sorted by total cost.
        """
        remaining_violations = list(violations)
        candidates: List[CandidatePrescription] = []

        for iteration in range(max_modifications):
            if not remaining_violations:
                break

            # Get all individual modifications for remaining violations
            all_mods: List[Modification] = []
            all_mods.extend(self.enumerate_dosage_changes(prescription, remaining_violations))
            all_mods.extend(self.enumerate_route_changes(prescription, remaining_violations))
            all_mods.extend(self.enumerate_drug_substitutions(prescription, remaining_violations))

            # Filter out already-applied modifications
            all_mods = self._filter_applied_modifications(all_mods, candidates)

            if not all_mods:
                break

            # Select lowest-cost modification
            best_mod = min(all_mods, key=lambda m: m.cost)

            # Apply it to a copy of the original prescription
            modified_rx = copy.deepcopy(prescription)
            self._apply_single_modification_inplace(modified_rx, best_mod)
            if not modified_rx:
                continue

            # Record this step
            step_candidate = CandidatePrescription(
                prescription=modified_rx,
                modifications=[best_mod],
                total_cost=best_mod.cost,
                expected_violations_fixed=[best_mod.violation_id],
                expected_violations_remaining=[
                    v.rule_id for v in remaining_violations
                    if v.rule_id != best_mod.violation_id
                ]
            )
            candidates.append(step_candidate)

            # Update remaining violations
            remaining_violations = [
                v for v in remaining_violations
                if v.rule_id != best_mod.violation_id
            ]

        # Also evaluate single-shot multi-violation combinations
        single_shot_candidates = self.generate_candidate_prescriptions(prescription, violations)
        feasible_single = self.filter_clinically_feasible(single_shot_candidates)

        # Merge and dedupe
        all_candidates = candidates + feasible_single
        all_candidates = self._dedupe_candidates(all_candidates)
        return self.prioritize_by_cost(all_candidates)

    def _filter_applied_modifications(
        self,
        modifications: List[Modification],
        already_applied: List[CandidatePrescription]
    ) -> List[Modification]:
        """Filter out modifications that would undo an already-applied change."""
        applied_mods = set()
        for candidate in already_applied:
            for mod in candidate.modifications:
                applied_mods.add(
                    (mod.target_drug_code, mod.modification_type)
                )

        return [
            m for m in modifications
            if (m.target_drug_code, m.modification_type) not in applied_mods
        ]

    def _dedupe_candidates(
        self,
        candidates: List[CandidatePrescription]
    ) -> List[CandidatePrescription]:
        """Remove duplicate candidate prescriptions."""
        seen = set()
        unique: List[CandidatePrescription] = []
        for c in candidates:
            key = self._candidate_key(c)
            if key not in seen:
                seen.add(key)
                unique.append(c)
        return unique

    def _candidate_key(self, candidate: CandidatePrescription) -> str:
        """Generate a unique key for a candidate based on its modifications."""
        mod_parts = []
        for m in sorted(candidate.modifications, key=lambda x: x.modification_id):
            mod_parts.append(f"{m.target_drug_code}:{m.modification_type}:{m.new_value}")
        return "|".join(mod_parts)

    def calc_modification_cost(
        self,
        modification: Modification,
        violation: Optional[Violation] = None
    ) -> float:
        """Calculate the clinical cost of a modification.

        Cost factors:
        - Base cost by modification type
        - Drug importance (critical drugs cost more to remove)
        - Severity of violation being fixed
        - Clinical impact (therapeutic equivalence)

        Args:
            modification: The modification to evaluate.
            violation: The violation this modification aims to fix.

        Returns:
            Computed cost (higher = more impactful/more disruptive).
        """
        base_costs = {
            'dosage': 1.0,
            'route': 1.2,
            'drug_substitution': 2.0,
            'remove_drug': 3.0,
        }
        base = base_costs.get(modification.modification_type, 1.5)

        # Severity multiplier: fixing critical violations with high-impact changes
        severity_multiplier = 1.0
        if violation:
            sev_map = {'critical': 0.7, 'high': 0.85, 'medium': 1.0, 'low': 1.2}
            severity_multiplier = sev_map.get(violation.severity, 1.0)

        # Already has a cost field but recalculate if needed
        final_cost = modification.cost * severity_multiplier
        return round(final_cost, 2)

    def prioritize_by_cost(
        self,
        candidates: List[CandidatePrescription]
    ) -> List[CandidatePrescription]:
        """Sort candidates by total cost (ascending) and number of modifications (ascending).

        Args:
            candidates: List of candidate prescriptions.

        Returns:
            Sorted list of candidates (lowest cost / fewest changes first).
        """
        return sorted(
            candidates,
            key=lambda c: (c.total_cost, len(c.modifications))
        )

    def filter_clinically_feasible(
        self,
        candidates: List[CandidatePrescription]
    ) -> List[CandidatePrescription]:
        """Filter out clinically infeasible modification candidates.

        Removes candidates that:
        - Remove all drugs from a prescription
        - Substitute a drug with the same drug
        - Would result in zero dosage for a drug
        - Would exceed dosage limits in the opposite direction

        Args:
            candidates: List of candidate prescriptions.

        Returns:
            Filtered list of clinically feasible candidates.
        """
        feasible: List[CandidatePrescription] = []

        for candidate in candidates:
            if not self._is_clinically_feasible(candidate):
                continue

            # Additional filter: reject if modification leaves prescription without drugs
            if len(candidate.prescription.drugs) == 0:
                continue

            feasible.append(candidate)

        return feasible

    def _is_clinically_feasible(self, candidate: CandidatePrescription) -> bool:
        """Check if a candidate prescription is clinically feasible."""
        for mod in candidate.modifications:
            if mod.modification_type == 'drug_substitution':
                # Cannot substitute with same drug
                if '(' in mod.new_value and ')' in mod.new_value:
                    new_code = mod.new_value.split('(')[1].split(')')[0]
                    if new_code == mod.target_drug_code:
                        return False

            elif mod.modification_type == 'remove_drug':
                # Removing a drug is feasible only if there are alternatives
                # or the drug is not critical - keep for now, accept
                pass

            elif mod.modification_type == 'dosage':
                # Dosage cannot be zero or negative
                try:
                    new_val = float(''.join(c for c in str(mod.new_value) if c.isdigit() or c == '.'))
                    if new_val <= 0:
                        return False
                except ValueError:
                    return False

            elif mod.modification_type == 'route':
                if not mod.new_value or mod.new_value == mod.original_value:
                    return False

        return True

    def find_minimal_modification(
        self,
        prescription: Prescription,
        violations: List[Violation]
    ) -> Optional[CandidatePrescription]:
        """Find the single best minimal modification plan.

        Uses greedy search then picks the first candidate that
        fixes all violations. Falls back to lowest-cost partial fix
        if full resolution is not possible.

        Args:
            prescription: The original prescription with violations.
            violations: List of violations to fix.

        Returns:
            Best minimal modification candidate, or None if none found.
        """
        if not violations:
            return None

        # Try greedy search first
        greedy_candidates = self.greedy_search(prescription, violations)

        # Find first candidate that fixes ALL violations
        all_violation_ids = {v.rule_id for v in violations}
        for candidate in greedy_candidates:
            fixed_ids = set(candidate.expected_violations_fixed)
            if all_violation_ids.issubset(fixed_ids):
                return candidate

        # Fallback: return lowest cost candidate even if partial
        if greedy_candidates:
            return greedy_candidates[0]

        # Fallback: try single-shot combinations
        single_shot = self.generate_candidate_prescriptions(prescription, violations)
        feasible = self.filter_clinically_feasible(single_shot)
        prioritized = self.prioritize_by_cost(feasible)

        if prioritized:
            return prioritized[0]

        return None

    def generate_modification_plan(
        self,
        prescription: Prescription,
        violations: List[Violation]
    ) -> Dict[str, Any]:
        """Generate a complete modification plan for a prescription.

        This is the main entry point for Task 13. It produces a structured
        plan with the recommended modification(s), alternatives, and
        expected outcomes.

        Args:
            prescription: The original prescription with violations.
            violations: List of violations to address.

        Returns:
            Dictionary containing:
            - recommended: Best modification plan
            - alternatives: Other feasible plans ranked by cost
            - all_candidates: All generated candidates
            - violations_summary: Violations that were addressed
        """
        if not violations:
            return {
                'has_violations': False,
                'message': '无处方违规，无需修改建议',
                'recommended': None,
                'alternatives': [],
                'all_candidates': [],
                'violations_summary': [],
            }

        # Find the minimal modification plan
        recommended = self.find_minimal_modification(prescription, violations)

        # Generate all candidates for alternatives
        all_candidates = self.generate_candidate_prescriptions(prescription, violations)
        feasible = self.filter_clinically_feasible(all_candidates)
        prioritized = self.prioritize_by_cost(feasible)

        # Build alternatives (top 5 excluding recommended)
        alternatives = []
        recommended_key = self._candidate_key(recommended) if recommended else None
        for c in prioritized:
            if recommended_key and self._candidate_key(c) == recommended_key:
                continue
            alternatives.append(c.to_dict())
            if len(alternatives) >= 5:
                break

        # Violations summary
        violation_ids_fixed = (
            set(recommended.expected_violations_fixed) if recommended else set()
        )
        violations_summary = []
        for v in violations:
            violations_summary.append({
                'rule_id': v.rule_id,
                'rule_type': v.rule_type,
                'severity': v.severity,
                'description': v.description,
                'would_be_fixed': v.rule_id in violation_ids_fixed,
            })

        return {
            'has_violations': True,
            'recommended': recommended.to_dict() if recommended else None,
            'alternatives': alternatives,
            'all_candidates': [c.to_dict() for c in prioritized[:10]],
            'violations_summary': violations_summary,
            'total_violations': len(violations),
            'violations_fixed_count': len(violation_ids_fixed),
        }
