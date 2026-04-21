"""Compliance advisor for generating human-readable prescription improvement suggestions.

This module takes the output from counterfactual reasoning and produces
actionable compliance advice in Chinese, showing:
- Probability improvement estimates
- Specific modification suggestions
- Alternative options ranked by cost
"""

from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field

from .counterfactual_engine import (
    CounterfactualEngine,
    CandidatePrescription,
    Modification,
)
from .violation import Violation, ViolationSet


@dataclass
class ComplianceAdvice:
    """A single piece of compliance advice."""
    advice_id: str
    advice_type: str  # probability, modification, alternative, summary
    priority: int  # 1=highest
    title: str
    content: str
    expected_benefit: str = ""
    modification: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            'advice_id': self.advice_id,
            'advice_type': self.advice_type,
            'priority': self.priority,
            'title': self.title,
            'content': self.content,
            'expected_benefit': self.expected_benefit,
            'modification': self.modification,
        }


@dataclass
class ComplianceReport:
    """Complete compliance report for a prescription."""
    prescription_id: str
    original_violation_prob: float
    advice_list: List[ComplianceAdvice] = field(default_factory=list)
    recommended_modification: Optional[Dict[str, Any]] = None
    alternatives: List[Dict[str, Any]] = field(default_factory=list)
    summary: str = ""
    has_violations: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            'prescription_id': self.prescription_id,
            'original_violation_prob': self.original_violation_prob,
            'has_violations': self.has_violations,
            'summary': self.summary,
            'recommended_modification': self.recommended_modification,
            'alternatives': self.alternatives,
            'advice_list': [a.to_dict() for a in self.advice_list],
        }

    def to_text(self) -> str:
        """Generate plain text report."""
        lines = []
        lines.append("=" * 60)
        lines.append(f"处方合规建议报告 - {self.prescription_id}")
        lines.append("=" * 60)
        lines.append(f"原始违规概率: {self.original_violation_prob:.1%}")
        lines.append("")

        if not self.has_violations:
            lines.append("✓ 该处方暂无违规问题")
            return "\n".join(lines)

        if self.summary:
            lines.append(f"【总体评估】{self.summary}")
            lines.append("")

        if self.recommended_modification:
            lines.append("【推荐修改方案】")
            mod = self.recommended_modification
            if 'modifications' in mod and mod['modifications']:
                for m in mod['modifications']:
                    lines.append(f"  • {m.get('description', m.get('title', '修改'))}")
            lines.append("")

        if self.alternatives:
            lines.append("【其他可行方案】")
            for i, alt in enumerate(self.alternatives[:3], 1):
                lines.append(f"  方案{i}:")
                if 'modifications' in alt and alt['modifications']:
                    for m in alt['modifications']:
                        lines.append(f"    - {m.get('description', '修改')}")
                lines.append("")

        lines.append("-" * 60)
        return "\n".join(lines)


class ComplianceAdvisor:
    """Generates compliance advice from violation analysis and counterfactual reasoning.

    Takes:
    - Original violation probability (from Bayesian model)
    - Rule violations (from rule engine)
    - Modification candidates (from counterfactual engine)

    Produces:
    - Human-readable compliance advice in Chinese
    - Probability improvement estimates
    - Ranked alternatives
    """

    def __init__(self, config_dir: str = "config"):
        """Initialize the compliance advisor.

        Args:
            config_dir: Path to configuration directory.
        """
        self.counterfactual_engine = CounterfactualEngine(config_dir)
        self.config_dir = config_dir

    def generate_probability_advice(
        self,
        original_prob: float,
        candidate: CandidatePrescription,
        target_prob: float = 0.15
    ) -> ComplianceAdvice:
        """Generate advice about probability improvement.

        Args:
            original_prob: Original violation probability (0-1).
            candidate: The candidate prescription with modifications.
            target_prob: Target probability after modification.

        Returns:
            ComplianceAdvice about probability improvement.
        """
        improvement = original_prob - target_prob
        improvement_pct = improvement * 100 if improvement > 0 else 0

        # Estimate new probability based on modifications
        # If we remove a violation, probability drops significantly
        num_violations_fixed = len(candidate.expected_violations_fixed)
        num_remaining = len(candidate.expected_violations_remaining)

        # Simple probability estimation
        if num_violations_fixed > 0 and num_remaining == 0:
            estimated_new_prob = max(target_prob, original_prob * 0.3)
        elif num_violations_fixed > 0:
            estimated_new_prob = original_prob * (num_remaining / (num_violations_fixed + num_remaining + 1))
        else:
            estimated_new_prob = original_prob

        prob_text = f"将{drug_name}从{mod.original_value}调整为{mod.new_value}"
        if candidate.modifications:
            mod = candidate.modifications[0]
            drug_name = mod.target_drug_name

        content = (
            f"预计违规概率从 {original_prob:.1%} 降至 {estimated_new_prob:.1%}，"
            f"降幅约 {improvement_pct:.1%}"
        )

        return ComplianceAdvice(
            advice_id=f"PROB_{candidate.candidate_id if hasattr(candidate, 'candidate_id') else '001'}",
            advice_type="probability",
            priority=1,
            title="合规概率提升建议",
            content=content,
            expected_benefit=f"预计提升 {improvement_pct:.1%}",
        )

    def generate_modification_advice(
        self,
        candidate: CandidatePrescription,
        original_prob: float
    ) -> ComplianceAdvice:
        """Generate advice for a specific modification.

        Args:
            candidate: Candidate prescription with modifications.
            original_prob: Original violation probability.

        Returns:
            ComplianceAdvice for the modification.
        """
        if not candidate.modifications:
            return self._empty_advice()

        mod = candidate.modifications[0]

        # Build content based on modification type
        if mod.modification_type == 'dosage':
            content = (
                f"调整{mod.target_drug_name}剂量："
                f"将 {mod.original_value} 改为 {mod.new_value}。"
                f"此修改预计可解决剂量相关的合规问题。"
            )
        elif mod.modification_type == 'route':
            content = (
                f"更改{mod.target_drug_name}给药途径："
                f"从 {mod.original_value} 改为 {mod.new_value}。"
                f"新途径更符合药品使用规范。"
            )
        elif mod.modification_type == 'drug_substitution':
            content = (
                f"替换{mod.target_drug_name}："
                f"将 {mod.original_value} 替换为 {mod.new_value}。"
                f"新药品可规避药物相互作用风险。"
            )
        elif mod.modification_type == 'remove_drug':
            content = (
                f"停用{mod.target_drug_name}：{mod.original_value}。"
                f"移除该药品可消除药物相互作用导致的合规风险。"
            )
        else:
            content = mod.description or "执行建议的处方修改"

        return ComplianceAdvice(
            advice_id=mod.modification_id,
            advice_type="modification",
            priority=1,
            title=f"修改建议：{mod.target_drug_name}",
            content=content,
            modification=mod.to_dict(),
        )

    def generate_alternative_advice(
        self,
        alternatives: List[CandidatePrescription],
        original_prob: float
    ) -> List[ComplianceAdvice]:
        """Generate advice for alternative modification options.

        Args:
            alternatives: List of alternative candidate prescriptions.
            original_prob: Original violation probability.

        Returns:
            List of ComplianceAdvice for alternatives.
        """
        advice_list = []

        for i, alt in enumerate(alternatives[:5], 1):
            if not alt.modifications:
                continue

            mod = alt.modifications[0]

            if mod.modification_type == 'dosage':
                desc = f"调整{mod.target_drug_name}剂量"
            elif mod.modification_type == 'route':
                desc = f"更改{mod.target_drug_name}途径"
            elif mod.modification_type == 'drug_substitution':
                desc = f"替换{mod.target_drug_name}"
            elif mod.modification_type == 'remove_drug':
                desc = f"停用{mod.target_drug_name}"
            else:
                desc = "其他修改"

            content = (
                f"方案{i}（代价: {alt.total_cost:.1f}）：{desc}，"
                f"将 {mod.original_value} → {mod.new_value}"
            )

            advice_list.append(ComplianceAdvice(
                advice_id=f"ALT_{i}",
                advice_type="alternative",
                priority=i + 1,
                title=f"备选方案{i}",
                content=content,
                modification=mod.to_dict(),
            ))

        return advice_list

    def generate_summary_report(
        self,
        prescription_id: str,
        original_prob: float,
        violations: List[Violation],
        modification_plan: Dict[str, Any]
    ) -> ComplianceReport:
        """Generate a complete compliance report.

        Args:
            prescription_id: ID of the prescription.
            original_prob: Original violation probability.
            violations: List of detected violations.
            modification_plan: Output from counterfactual engine's generate_modification_plan.

        Returns:
            Complete ComplianceReport.
        """
        report = ComplianceReport(
            prescription_id=prescription_id,
            original_violation_prob=original_prob,
            has_violations=len(violations) > 0,
        )

        if not violations:
            report.summary = "该处方未检测到合规问题，符合医保审核规则。"
            return report

        # Generate summary text
        severity_counts = self._count_by_severity(violations)
        summary_parts = []

        if severity_counts['critical'] > 0:
            summary_parts.append(f"严重违规{severity_counts['critical']}项")
        if severity_counts['high'] > 0:
            summary_parts.append(f"高度风险{severity_counts['high']}项")
        if severity_counts['medium'] > 0:
            summary_parts.append(f"中度风险{severity_counts['medium']}项")

        report.summary = f"检测到{'、'.join(summary_parts)}，建议按推荐方案调整。"

        # Process recommended modification
        recommended = modification_plan.get('recommended')
        if recommended:
            report.recommended_modification = recommended
            # Generate advice for recommended
            if 'modifications' in recommended and recommended['modifications']:
                mod_data = recommended['modifications'][0]
                mod = Modification(
                    modification_id=mod_data.get('modification_id', ''),
                    prescription_id=prescription_id,
                    violation_id=mod_data.get('violation_id', ''),
                    modification_type=mod_data.get('modification_type', ''),
                    target_drug_code=mod_data.get('target_drug_code', ''),
                    target_drug_name=mod_data.get('target_drug_name', ''),
                    original_value=mod_data.get('original_value', ''),
                    new_value=mod_data.get('new_value', ''),
                    cost=mod_data.get('cost', 1.0),
                    description=mod_data.get('description', ''),
                )
                candidate = CandidatePrescription(
                    prescription=None,  # Not needed for advice
                    modifications=[mod],
                    total_cost=recommended.get('total_cost', 0),
                    expected_violations_fixed=recommended.get('violations_fixed', []),
                    expected_violations_remaining=recommended.get('violations_remaining', []),
                )

                report.advice_list.append(
                    self.generate_modification_advice(candidate, original_prob)
                )

                # Probability improvement advice
                prob_advice = self._create_probability_advice(
                    original_prob, recommended
                )
                if prob_advice:
                    report.advice_list.append(prob_advice)

        # Process alternatives
        alternatives_data = modification_plan.get('alternatives', [])
        report.alternatives = alternatives_data

        alt_candidates = []
        for alt in alternatives_data:
            if 'modifications' in alt and alt['modifications']:
                mod_data = alt['modifications'][0]
                mod = Modification(
                    modification_id=mod_data.get('modification_id', ''),
                    prescription_id=prescription_id,
                    violation_id=mod_data.get('violation_id', ''),
                    modification_type=mod_data.get('modification_type', ''),
                    target_drug_code=mod_data.get('target_drug_code', ''),
                    target_drug_name=mod_data.get('target_drug_name', ''),
                    original_value=mod_data.get('original_value', ''),
                    new_value=mod_data.get('new_value', ''),
                    cost=mod_data.get('cost', 1.0),
                    description=mod_data.get('description', ''),
                )
                alt_candidates.append(CandidatePrescription(
                    prescription=None,
                    modifications=[mod],
                    total_cost=alt.get('total_cost', 0),
                ))

        if alt_candidates:
            alt_advice = self.generate_alternative_advice(alt_candidates, original_prob)
            report.advice_list.extend(alt_advice)

        return report

    def _create_probability_advice(
        self,
        original_prob: float,
        recommended: Dict[str, Any]
    ) -> Optional[ComplianceAdvice]:
        """Create probability improvement advice from recommended modification."""
        violations_fixed = recommended.get('violations_fixed', [])
        violations_remaining = recommended.get('violations_remaining', [])

        if not violations_fixed:
            return None

        # Estimate new probability
        if not violations_remaining:
            # All violations fixed - significant improvement
            estimated_new = original_prob * 0.25
            improvement = original_prob - estimated_new
        else:
            # Partial fix
            total_violations = len(violations_fixed) + len(violations_remaining)
            fixed_ratio = len(violations_fixed) / total_violations
            estimated_new = original_prob * (1 - fixed_ratio * 0.7)
            improvement = original_prob - estimated_new

        content = (
            f"执行推荐修改后，预计违规概率从 {original_prob:.1%} "
            f"降至 {estimated_new:.1%}，改善幅度约 {improvement:.1%}"
        )

        return ComplianceAdvice(
            advice_id="PROB_IMPROVE",
            advice_type="probability",
            priority=1,
            title="预期合规改善",
            content=content,
            expected_benefit=f"预计提升 {(improvement / original_prob * 100):.0f}%" if original_prob > 0 else "0%",
        )

    def _count_by_severity(self, violations: List[Violation]) -> Dict[str, int]:
        """Count violations by severity level."""
        counts = {'critical': 0, 'high': 0, 'medium': 0, 'low': 0}
        for v in violations:
            sev = v.severity.lower()
            if sev in counts:
                counts[sev] += 1
        return counts

    def _empty_advice(self) -> ComplianceAdvice:
        """Return an empty advice object."""
        return ComplianceAdvice(
            advice_id="EMPTY",
            advice_type="summary",
            priority=99,
            title="无建议",
            content="未找到适用的合规建议",
        )

    def format_advice_text(self, advice: ComplianceAdvice) -> str:
        """Format a single advice as readable Chinese text.

        Args:
            advice: The ComplianceAdvice to format.

        Returns:
            Formatted text string.
        """
        lines = []
        lines.append(f"[{advice.title}]")
        lines.append(advice.content)
        if advice.expected_benefit:
            lines.append(f"预期效果: {advice.expected_benefit}")
        return "\n".join(lines)

    def format_report_text(self, report: ComplianceReport) -> str:
        """Format a complete report as readable Chinese text.

        Args:
            report: The ComplianceReport to format.

        Returns:
            Formatted text string.
        """
        return report.to_text()
