"""CLI colored output reporter for prescription violation analysis.

This module provides colored CLI output for displaying:
- Violation probability with color-coded risk level
- Rule violation details
- Compliance advice
- Batch summary statistics

Uses colorama for cross-platform colored terminal output.
"""

import sys
import os
from datetime import datetime
from typing import List, Optional, TextIO

# Try to import colorama, fall back to plain text if not available
try:
    from colorama import init, Fore, Back, Style, AnsiToWin32
    init(autoreset=True)
    _HAS_COLORAMA = True
except ImportError:
    _HAS_COLORAMA = False
    # Stub implementations for when colorama is not available
    class Fore:
        RED = GREEN = YELLOW = BLUE = CYAN = MAGENTA = WHITE = RESET = ''
        BLACK = BRIGHT_BLACK = BRIGHT_RED = BRIGHT_GREEN = BRIGHT_YELLOW = ''
        BRIGHT_BLUE = BRIGHT_CYAN = BRIGHT_MAGENTA = BRIGHT_WHITE = BRIGHT_RESET = ''

    class Back:
        BLACK = RED = GREEN = YELLOW = BLUE = MAGENTA = CYAN = WHITE = RESET = ''

    class Style:
        RESET_ALL = BRIGHT = DIM = NORMAL = ''
        RESET = BRIGHT_RESET = DIM_RESET = ''

from ..predict import PredictionResult, BatchPredictionResult
from ..engine.violation import Violation, Severity
from ..engine.compliance_advisor import ComplianceReport, ComplianceAdvice


# ANSI color codes (fallback when colorama not available)
class _AnsiColors:
    RED = '\033[91m'
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    BLUE = '\033[94m'
    MAGENTA = '\033[95m'
    CYAN = '\033[96m'
    WHITE = '\033[97m'
    BOLD = '\033[1m'
    DIM = '\033[2m'
    RESET = '\033[0m'

    @classmethod
    def dark(cls, c):
        return c  # Simplified for non-colorama fallback


class ColoredReporter:
    """Colored CLI reporter for prescription violation analysis results.

    Provides formatted, color-coded terminal output for:
    - Single prescription prediction results
    - Batch prediction summaries
    - Rule violation details
    - Compliance advice and recommendations

    Usage:
        reporter = ColoredReporter()
        reporter.print_violation_probability(result)
        reporter.print_violation_list(result.rule_violations)
        reporter.print_compliance_advice(result.compliance_report)
    """

    # Color scheme based on risk level
    COLORS = {
        'critical': _AnsiColors.RED if not _HAS_COLORAMA else Fore.RED,
        'high': _AnsiColors.RED if not _HAS_COLORAMA else Fore.RED,
        'medium': _AnsiColors.YELLOW if not _HAS_COLORAMA else Fore.YELLOW,
        'low': _AnsiColors.GREEN if not _HAS_COLORAMA else Fore.GREEN,
        'safe': _AnsiColors.GREEN if not _HAS_COLORAMA else Fore.GREEN,
        'info': _AnsiColors.CYAN if not _HAS_COLORAMA else Fore.CYAN,
        'bold': _AnsiColors.BOLD if not _HAS_COLORAMA else Style.BRIGHT,
        'dim': _AnsiColors.DIM if not _HAS_COLORAMA else Style.DIM,
        'reset': _AnsiColors.RESET if not _HAS_COLORAMA else Style.RESET_ALL,
    }

    SEVERITY_SYMBOLS = {
        'critical': '✗',
        'high': '△',
        'medium': '◇',
        'low': '○',
    }

    def __init__(self, output: Optional[TextIO] = None, use_color: bool = True):
        """Initialize the colored reporter.

        Args:
            output: Output stream (default: sys.stdout)
            use_color: Whether to use colored output (default: True)
        """
        self.output = output or sys.stdout
        self.use_color = use_color and _HAS_COLORAMA

    def _color(self, text: str, color_key: str) -> str:
        """Apply color to text.

        Args:
            text: Text to colorize
            color_key: Color key (critical, high, medium, low, safe, info, bold, dim)

        Returns:
            Colorized text string
        """
        if not self.use_color:
            return text
        color = self.COLORS.get(color_key, self.COLORS['reset'])
        return f"{color}{text}{self.COLORS['reset']}"

    def _color_severity(self, severity: str) -> str:
        """Get color for severity level."""
        return self._color(severity.upper(), severity.lower())

    def _severity_symbol(self, severity: str) -> str:
        """Get symbol for severity level."""
        return self.SEVERITY_SYMBOLS.get(severity.lower(), '•')

    def _prob_to_color(self, prob: float) -> str:
        """Convert probability to appropriate color key.

        Args:
            prob: Probability value (0-1)

        Returns:
            Color key
        """
        if prob >= 0.7:
            return 'critical'
        elif prob >= 0.5:
            return 'high'
        elif prob >= 0.3:
            return 'medium'
        else:
            return 'safe'

    def _prob_to_text(self, prob: float) -> str:
        """Convert probability to risk level text.

        Args:
            prob: Probability value (0-1)

        Returns:
            Risk level text in Chinese
        """
        if prob >= 0.7:
            return '极高风险'
        elif prob >= 0.5:
            return '高风险'
        elif prob >= 0.3:
            return '中风险'
        elif prob >= 0.15:
            return '低风险'
        else:
            return '合规'

    def print_violation_probability(
        self,
        result: PredictionResult,
        show_bar: bool = True
    ) -> None:
        """Print violation probability with color coding.

        Args:
            result: PredictionResult from prescription analysis
            show_bar: Whether to show visual probability bar
        """
        prob = result.violation_probability
        prob_pct = prob * 100
        color_key = self._prob_to_color(prob)
        risk_text = self._prob_to_text(prob)

        # Header
        header = self._color('━' * 50, 'bold')
        self._print(f"\n{header}")
        self._print(f"  处方ID: {self._color(result.prescription_id, 'bold')}")
        self._print(f"  分析时间: {result.prediction_timestamp or datetime.now().isoformat()}")
        self._print(header)

        # Probability display
        prob_color = self._color_severity(color_key)
        self._print(f"\n  违规概率: {prob_color}{prob_pct:.1f}%")
        self._print(f"  风险等级: {prob_color}{risk_text}")

        if result.normal_probability >= 0:
            normal_pct = result.normal_probability * 100
            self._print(f"  合规概率: {self._color(f'{normal_pct:.1f}%', 'safe')}")

        # High risk indicator
        if result.is_high_risk:
            indicator = self._color('  ⚠ 高风险处方', 'critical')
            self._print(indicator)

        # Visual probability bar
        if show_bar:
            bar_width = 30
            filled = int(prob * bar_width)
            empty = bar_width - filled

            # Choose bar color based on risk
            bar_color_key = color_key
            bar_empty_color = 'dim'

            bar_filled = self._color('█' * filled, bar_color_key)
            bar_empty = self._color('░' * empty, bar_empty_color)
            bar = f"  [{bar_filled}{bar_empty}]"

            self._print(bar)
            prob_label = self._color('合规概率', 'dim')
            self._print(f"  {'违规概率':^10} {prob_label:^10}")

        # Violation summary
        if result.has_violations:
            counts = result.get_violation_summary()
            summary_parts = []
            for sev in ['critical', 'high', 'medium', 'low']:
                if counts.get(sev, 0) > 0:
                    sev_color = self._color_severity(sev)
                    summary_parts.append(f"{sev_color}{counts[sev]}项{sev}")
            self._print(f"\n  规则违规: {', '.join(summary_parts)}")
        else:
            self._print(f"\n  {self._color('✓ 暂未检测到规则违规', 'safe')}")

        self._print(header)

    def print_violation_list(
        self,
        violations: List[Violation],
        show_recommendations: bool = True
    ) -> None:
        """Print list of rule violations with color coding.

        Args:
            violations: List of Violation objects
            show_recommendations: Whether to show recommendations
        """
        if not violations:
            self._print(f"\n  {self._color('✓ 无规则违规', 'safe')}")
            return

        self._print(f"\n{self._color('━' * 50, 'bold')}")
        self._print(f"  {self._color('规则违规详情', 'bold')}")
        self._print(self._color('━' * 50, 'bold'))

        for i, v in enumerate(violations, 1):
            sev = v.severity.lower()
            sev_color = self._color_severity(sev)
            symbol = self._severity_symbol(sev)

            # Violation header
            self._print(f"\n  {sev_color}{symbol} [{i}] {sev.upper()}")
            self._print(f"     规则ID: {v.rule_id}")
            self._print(f"     类型: {v.rule_type}")

            # Description
            self._print(f"     描述: {v.description}")

            # Drug codes if present
            if v.drug_names:
                drugs_str = ', '.join(v.drug_names)
                self._print(f"     涉及药品: {drugs_str}")

            # Actual vs expected
            if v.actual_value is not None:
                self._print(f"     实际值: {self._color(str(v.actual_value), sev)}")
            if v.expected_value is not None:
                self._print(f"     期望值: {self._color(str(v.expected_value), 'safe')}")

            # Recommendation
            if show_recommendations and v.recommendation:
                self._print(f"     {self._color('建议:', 'info')} {v.recommendation}")

        self._print(f"\n{self._color('━' * 50, 'dim')}")

    def print_compliance_advice(
        self,
        report: Optional[ComplianceReport],
        show_alternatives: bool = True
    ) -> None:
        """Print compliance advice and recommendations.

        Args:
            report: ComplianceReport from analysis
            show_alternatives: Whether to show alternative solutions
        """
        if not report:
            self._print(f"\n  {self._color('ℹ 无合规建议（未生成报告）', 'dim')}")
            return

        if not report.has_violations:
            self._print(f"\n  {self._color('✓ 该处方符合医保审核规则', 'safe')}")
            return

        self._print(f"\n{self._color('━' * 50, 'bold')}")
        self._print(f"  {self._color('合规建议', 'bold')}")
        self._print(self._color('━' * 50, 'bold'))

        # Summary
        if report.summary:
            self._print(f"\n  {self._color('【总体评估】', 'info')}")
            self._print(f"  {report.summary}")

        # Recommended modification
        if report.recommended_modification:
            self._print(f"\n  {self._color('【推荐修改方案】', 'bold')}")
            mods = report.recommended_modification.get('modifications', [])
            for mod in mods:
                mod_type = mod.get('modification_type', '')
                drug = mod.get('target_drug_name', '')
                old_val = mod.get('original_value', '')
                new_val = mod.get('new_value', '')
                desc = mod.get('description', '')

                if mod_type == 'dosage':
                    advice_text = f"调整 {drug} 剂量: {old_val} → {new_val}"
                elif mod_type == 'route':
                    advice_text = f"更改 {drug} 途径: {old_val} → {new_val}"
                elif mod_type == 'drug_substitution':
                    advice_text = f"替换 {drug}: {old_val} → {new_val}"
                elif mod_type == 'remove_drug':
                    advice_text = f"停用 {drug}"
                else:
                    advice_text = desc or f"修改 {drug}"

                self._print(f"  • {self._color(advice_text, 'high')}")
                if desc and desc != advice_text:
                    self._print(f"    {self._color(desc, 'dim')}")

        # Probability improvement
        for advice in report.advice_list:
            if advice.advice_type == 'probability':
                self._print(f"\n  {self._color('【预期改善】', 'info')}")
                self._print(f"  {advice.content}")

        # Alternatives
        if show_alternatives and report.alternatives:
            self._print(f"\n  {self._color('【其他可行方案】', 'info')}")
            for i, alt in enumerate(report.alternatives[:3], 1):
                self._print(f"\n   方案{i}:")
                mods = alt.get('modifications', [])
                for mod in mods:
                    drug = mod.get('target_drug_name', '')
                    old_val = mod.get('original_value', '')
                    new_val = mod.get('new_value', '')
                    cost = alt.get('total_cost', 0)
                    self._print(f"   • {drug}: {old_val} → {new_val}")
                    self._print(f"     {self._color(f'(改动代价: {cost:.1f})', 'dim')}")

        self._print(f"\n{self._color('━' * 50, 'dim')}")

    def print_batch_summary(self, batch_result: BatchPredictionResult) -> None:
        """Print batch prediction summary statistics.

        Args:
            batch_result: BatchPredictionResult from batch analysis
        """
        self._print(f"\n{self._color('━' * 50, 'bold')}")
        self._print(f"  {self._color('批量预测汇总报告', 'bold')}")
        self._print(self._color('━' * 50, 'bold'))

        # Overall statistics
        total = batch_result.total_count
        high_risk = batch_result.high_risk_count
        violations = batch_result.violation_count
        high_risk_rate = batch_result.high_risk_count / total if total > 0 else 0
        violation_rate = batch_result.violation_count / total if total > 0 else 0

        self._print(f"\n  总处方数: {self._color(str(total), 'bold')}")
        self._print(f"  高风险处方: {self._color(str(high_risk), 'high') if high_risk > 0 else str(high_risk)} ({high_risk_rate:.1%})")
        self._print(f"  规则违规处方: {self._color(str(violations), 'medium') if violations > 0 else str(violations)} ({violation_rate:.1%})")

        # Probability statistics from summary
        if batch_result.summary:
            avg_prob = batch_result.summary.get('avg_violation_probability', 0)
            if avg_prob > 0:
                prob_color_key = self._prob_to_color(avg_prob)
                self._print(f"  平均违规概率: {self._color(f'{avg_prob * 100:.1f}%', prob_color_key)}")

        # Risk distribution
        if batch_result.results:
            risk_counts = {'critical': 0, 'high': 0, 'medium': 0, 'low': 0, 'safe': 0}
            for r in batch_result.results:
                prob = r.violation_probability
                if prob >= 0.7:
                    risk_counts['critical'] += 1
                elif prob >= 0.5:
                    risk_counts['high'] += 1
                elif prob >= 0.3:
                    risk_counts['medium'] += 1
                elif prob >= 0.15:
                    risk_counts['low'] += 1
                else:
                    risk_counts['safe'] += 1

            self._print(f"\n  {self._color('风险分布:', 'bold')}")
            for risk, count in risk_counts.items():
                if count > 0:
                    pct = count / total * 100
                    color_key = risk if risk != 'safe' else 'safe'
                    bar_len = int(count / total * 20)
                    bar = '█' * bar_len + '░' * (20 - bar_len)
                    self._print(f"    {self._color_severity(color_key)}{risk.upper():8}: {self._color(bar, color_key)} {count:3} ({pct:.0f}%)")

        self._print(f"\n{self._color('━' * 50, 'dim')}")

    def print_full_report(self, result: PredictionResult) -> None:
        """Print a complete single prescription report.

        Args:
            result: PredictionResult to display
        """
        # Probability section
        self.print_violation_probability(result)

        # Violations section
        self._print("")
        self.print_violation_list(result.rule_violations)

        # Advice section
        self._print("")
        self.print_compliance_advice(result.compliance_report)

    def print_batch_item(self, result: PredictionResult, index: int) -> None:
        """Print a single result from batch processing.

        Args:
            result: PredictionResult to display
            index: Index number in batch
        """
        prob = result.violation_probability
        prob_pct = prob * 100
        color_key = self._prob_to_color(prob)
        risk_text = self._prob_to_text(prob)

        prob_color = self._color_severity(color_key)

        # Short form output
        self._print(f"\n[{index:3}] {result.prescription_id}")
        self._print(f"      违规概率: {prob_color}{prob_pct:.1f}% {risk_text}")

        if result.has_violations:
            counts = result.get_violation_summary()
            parts = []
            for sev in ['critical', 'high', 'medium', 'low']:
                if counts.get(sev, 0) > 0:
                    parts.append(f"{self._color_severity(sev)}{counts[sev]}{sev}")
            self._print(f"      违规: {', '.join(parts)}")

        if result.is_high_risk:
            self._print(f"      {self._color('⚠ 高风险', 'critical')}")

    def export_text_report(
        self,
        result: PredictionResult,
        file_path: Optional[str] = None
    ) -> str:
        """Export prediction result as plain text report.

        Args:
            result: PredictionResult to export
            file_path: Optional file path to write to

        Returns:
            Text report string
        """
        lines = []
        lines.append("=" * 60)
        lines.append(f"处方违规风险分析报告 - {result.prescription_id}")
        lines.append("=" * 60)
        lines.append(f"分析时间: {result.prediction_timestamp or datetime.now().isoformat()}")
        lines.append("")

        # Probability
        prob_pct = result.violation_probability * 100
        lines.append(f"【违规概率】 {prob_pct:.1f}%")
        lines.append(f"【风险等级】 {self._prob_to_text(result.violation_probability)}")
        if result.normal_probability >= 0:
            lines.append(f"【合规概率】 {result.normal_probability * 100:.1f}%")
        lines.append("")

        # High risk indicator
        if result.is_high_risk:
            lines.append("⚠ 高风险处方")
            lines.append("")

        # Violations
        if result.has_violations:
            lines.append("-" * 60)
            lines.append("【规则违规详情】")
            lines.append("-" * 60)
            for i, v in enumerate(result.rule_violations, 1):
                lines.append(f"\n[{i}] {v.severity.upper()} - {v.rule_id}")
                lines.append(f"  类型: {v.rule_type}")
                lines.append(f"  描述: {v.description}")
                if v.drug_names:
                    lines.append(f"  涉及药品: {', '.join(v.drug_names)}")
                if v.actual_value is not None:
                    lines.append(f"  实际值: {v.actual_value}")
                if v.expected_value is not None:
                    lines.append(f"  期望值: {v.expected_value}")
                if v.recommendation:
                    lines.append(f"  建议: {v.recommendation}")
            lines.append("")

        # Compliance advice
        if result.compliance_report and result.compliance_report.has_violations:
            report = result.compliance_report
            lines.append("-" * 60)
            lines.append("【合规建议】")
            lines.append("-" * 60)

            if report.summary:
                lines.append(f"\n总体评估: {report.summary}")
                lines.append("")

            if report.recommended_modification:
                lines.append("推荐修改方案:")
                mods = report.recommended_modification.get('modifications', [])
                for mod in mods:
                    drug = mod.get('target_drug_name', '')
                    old_val = mod.get('original_value', '')
                    new_val = mod.get('new_value', '')
                    mod_type = mod.get('modification_type', '')
                    if mod_type == 'dosage':
                        lines.append(f"  • 调整 {drug} 剂量: {old_val} → {new_val}")
                    elif mod_type == 'route':
                        lines.append(f"  • 更改 {drug} 途径: {old_val} → {new_val}")
                    elif mod_type == 'drug_substitution':
                        lines.append(f"  • 替换 {drug}: {old_val} → {new_val}")
                    elif mod_type == 'remove_drug':
                        lines.append(f"  • 停用 {drug}")
                    else:
                        lines.append(f"  • {mod.get('description', '')}")

            if report.alternatives:
                lines.append("\n其他可行方案:")
                for i, alt in enumerate(report.alternatives[:3], 1):
                    lines.append(f"  方案{i}:")
                    mods = alt.get('modifications', [])
                    for mod in mods:
                        drug = mod.get('target_drug_name', '')
                        old_val = mod.get('original_value', '')
                        new_val = mod.get('new_value', '')
                        lines.append(f"    • {drug}: {old_val} → {new_val}")
                    lines.append(f"    (改动代价: {alt.get('total_cost', 0):.1f})")

            lines.append("")

        lines.append("=" * 60)
        lines.append("报告结束")
        lines.append("=" * 60)

        text = "\n".join(lines)

        # Write to file if path provided
        if file_path:
            with open(file_path, 'w', encoding='utf-8') as f:
                f.write(text)

        return text

    def export_batch_text_report(
        self,
        batch_result: BatchPredictionResult,
        file_path: Optional[str] = None
    ) -> str:
        """Export batch prediction results as plain text report.

        Args:
            batch_result: BatchPredictionResult to export
            file_path: Optional file path to write to

        Returns:
            Text report string
        """
        lines = []
        lines.append("=" * 60)
        lines.append("批量处方违规风险分析报告")
        lines.append("=" * 60)
        lines.append(f"生成时间: {datetime.now().isoformat()}")
        lines.append("")

        # Summary statistics
        total = batch_result.total_count
        high_risk = batch_result.high_risk_count
        violations = batch_result.violation_count
        high_risk_rate = high_risk / total if total > 0 else 0
        violation_rate = violations / total if total > 0 else 0

        lines.append("【汇总统计】")
        lines.append(f"  总处方数: {total}")
        lines.append(f"  高风险处方: {high_risk} ({high_risk_rate:.1%})")
        lines.append(f"  规则违规处方: {violations} ({violation_rate:.1%})")
        lines.append("")

        # Individual results
        lines.append("-" * 60)
        lines.append("【各处方详情】")
        lines.append("-" * 60)

        for i, result in enumerate(batch_result.results, 1):
            lines.append("")
            lines.append(f"[{i}] 处方ID: {result.prescription_id}")
            lines.append(f"    违规概率: {result.violation_probability * 100:.1f}%")
            lines.append(f"    风险等级: {self._prob_to_text(result.violation_probability)}")
            if result.has_violations:
                counts = result.get_violation_summary()
                lines.append(f"    违规项数: {sum(counts.values())}")
            if result.is_high_risk:
                lines.append(f"    ⚠ 高风险")

        lines.append("")
        lines.append("=" * 60)
        lines.append("报告结束")
        lines.append("=" * 60)

        text = "\n".join(lines)

        # Write to file if path provided
        if file_path:
            with open(file_path, 'w', encoding='utf-8') as f:
                f.write(text)

        return text

    def _print(self, text: str) -> None:
        """Print text to output stream.

        Args:
            text: Text to print
        """
        print(text, file=self.output)

    def set_color(self, enabled: bool) -> None:
        """Enable or disable colored output.

        Args:
            enabled: Whether to use colors
        """
        self.use_color = enabled and _HAS_COLORAMA


# Module-level convenience functions

def print_prediction(result: PredictionResult) -> None:
    """Print a single prediction result with colors.

    Args:
        result: PredictionResult to display
    """
    reporter = ColoredReporter()
    reporter.print_full_report(result)


def print_batch(batch_result: BatchPredictionResult) -> None:
    """Print batch prediction summary with colors.

    Args:
        batch_result: BatchPredictionResult to display
    """
    reporter = ColoredReporter()
    reporter.print_batch_summary(batch_result)


def export_to_file(
    result: PredictionResult,
    file_path: str
) -> None:
    """Export prediction result to text file.

    Args:
        result: PredictionResult to export
        file_path: Output file path
    """
    reporter = ColoredReporter()
    reporter.export_text_report(result, file_path)
