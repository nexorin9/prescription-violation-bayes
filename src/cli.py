#!/usr/bin/env python3
"""
Command-line interface for Prescription Violation Bayesian Prediction System.

Usage:
    python -m src.cli predict <prescription_json>
    python -m src.cli batch <file.csv>
    python -m src.cli rules-check <prescription_json>
    python -m src.cli model-info
"""

import argparse
import json
import sys
import os
from pathlib import Path
from typing import Optional, Dict, Any, List

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.predict import PrescriptionPredictor, PredictionResult, BatchPredictionResult
from src.data.prescription_parser import PrescriptionParser
from src.engine.rule_engine import RuleEngine
from src.engine.violation import ViolationSet


def format_violation_probability(prob: float) -> str:
    """Format probability as percentage with color hint."""
    pct = prob * 100
    if pct >= 75:
        level = "极高"
    elif pct >= 50:
        level = "高"
    elif pct >= 25:
        level = "中"
    else:
        level = "低"
    return f"{pct:.1f}% ({level})"


def print_prediction_result(result: PredictionResult, verbose: bool = False) -> None:
    """Print a single prediction result to console."""
    print("\n" + "=" * 60)
    print(f"处方编号: {result.prescription_id}")
    print("=" * 60)

    # Risk level
    risk = "高风险" if result.is_high_risk else "低风险"
    risk_color = "\033[91m" if result.is_high_risk else "\033[92m"
    print(f"风险等级: {risk_color}{risk}\033[0m")

    # Probability
    print(f"违规概率: {format_violation_probability(result.violation_probability)}")
    print(f"正常概率: {format_violation_probability(result.normal_probability)}")

    # Rule violations
    if result.has_violations:
        print(f"\n发现 {len(result.rule_violations)} 条规则违规:")
        for i, v in enumerate(result.rule_violations, 1):
            sev_display = {
                'critical': '\033[91m严重\033[0m',
                'high': '\033[93m高\033[0m',
                'medium': '\033[93m中\033[0m',
                'low': '\033[92m低\033[0m',
            }.get(v.severity.lower(), v.severity)
            print(f"  {i}. [{sev_display}] {v.rule_id}: {v.description}")
            if verbose and v.suggestion:
                print(f"     建议: {v.suggestion}")
    else:
        print("\n未发现规则违规")

    # Compliance report
    if result.compliance_report and verbose:
        print(f"\n合规建议:")
        print(f"  总结: {result.compliance_report.summary}")
        if result.compliance_report.modifications:
            print(f"  建议改动数: {len(result.compliance_report.modifications)}")
            for mod in result.compliance_report.modifications[:3]:
                print(f"    - {mod.description} (概率提升: {mod.probability_improvement:.1%})")


def print_batch_summary(batch_result: BatchPredictionResult) -> None:
    """Print batch prediction summary."""
    print("\n" + "=" * 60)
    print("批量预测汇总")
    print("=" * 60)
    print(f"处理总数: {batch_result.total_count}")
    print(f"高风险数: {batch_result.high_risk_count} ({batch_result.high_risk_count / batch_result.total_count * 100:.1f}%)")
    print(f"规则违规数: {batch_result.violation_count} ({batch_result.violation_count / batch_result.total_count * 100:.1f}%)")

    if batch_result.summary:
        avg_prob = batch_result.summary.get('avg_violation_probability', 0)
        print(f"平均违规概率: {avg_prob * 100:.1f}%")

    # List high-risk prescriptions
    high_risk_results = [r for r in batch_result.results if r.is_high_risk]
    if high_risk_results:
        print(f"\n高风险处方列表 (前10条):")
        for r in high_risk_results[:10]:
            print(f"  - {r.prescription_id}: {format_violation_probability(r.violation_probability)}")


def cmd_predict(args: argparse.Namespace) -> int:
    """Handle predict command - single prescription prediction."""
    try:
        # Load prescription data
        if args.prescription == '-':
            # Read from stdin
            data = json.load(sys.stdin)
        else:
            with open(args.prescription, 'r', encoding='utf-8') as f:
                data = json.load(f)

        # Initialize predictor
        predictor = PrescriptionPredictor(
            model_path=args.model,
            config_dir=args.config,
            data_dir=args.data,
        )
        predictor.load_components()

        # Predict
        result = predictor.predict_from_dict(data)

        # Print result
        print_prediction_result(result, verbose=args.verbose)

        # Save to file if requested
        if args.output:
            with open(args.output, 'w', encoding='utf-8') as f:
                json.dump(result.to_dict(), f, ensure_ascii=False, indent=2)
            print(f"\n结果已保存到: {args.output}")

        # JSON output mode
        if args.json:
            print(result.to_json())

        return 0 if not result.is_high_risk else 1

    except Exception as e:
        print(f"错误: {e}", file=sys.stderr)
        return 2


def cmd_batch(args: argparse.Namespace) -> int:
    """Handle batch command - batch prediction from file."""
    try:
        file_path = args.file

        if not os.path.exists(file_path):
            print(f"错误: 文件不存在: {file_path}", file=sys.stderr)
            return 2

        # Initialize predictor
        predictor = PrescriptionPredictor(
            model_path=args.model,
            config_dir=args.config,
            data_dir=args.data,
        )
        predictor.load_components()

        # Load prescriptions
        parser = PrescriptionParser()
        prescriptions = parser.parse_file(file_path)

        if not prescriptions:
            print("错误: 未找到有效处方数据", file=sys.stderr)
            return 2

        print(f"正在处理 {len(prescriptions)} 条处方...")

        # Batch predict
        high_risk_only = args.high_risk_only
        batch_result = predictor.batch_predict(prescriptions, high_risk_only=high_risk_only)

        # Print summary
        print_batch_summary(batch_result)

        # Save to file if requested
        if args.output:
            with open(args.output, 'w', encoding='utf-8') as f:
                json.dump(batch_result.to_dict(), f, ensure_ascii=False, indent=2)
            print(f"\n结果已保存到: {args.output}")

        # JSON output mode
        if args.json:
            print(batch_result.to_json())

        # Return non-zero if there are high-risk prescriptions
        return 0 if batch_result.high_risk_count == 0 else 1

    except Exception as e:
        print(f"错误: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        return 2


def cmd_rules_check(args: argparse.Namespace) -> int:
    """Handle rules-check command - check prescription against rules only."""
    try:
        # Load prescription data
        if args.prescription == '-':
            data = json.load(sys.stdin)
        else:
            with open(args.prescription, 'r', encoding='utf-8') as f:
                data = json.load(f)

        # Initialize rule engine
        rule_engine = RuleEngine(args.config)

        # Parse prescription
        parser = PrescriptionParser()
        prescription = parser.parse_from_dict(data)

        # Check rules
        result = rule_engine.check_all(prescription)
        violation_set = ViolationSet.from_rule_check_result(result)

        # Print violations
        print("\n" + "=" * 60)
        print("规则检查结果")
        print("=" * 60)
        print(f"处方编号: {prescription.prescription_id}")

        if violation_set.has_violations():
            print(f"\n发现 {len(violation_set.violations)} 条规则违规:")
            for i, v in enumerate(violation_set.violations, 1):
                sev_display = {
                    'critical': '\033[91m严重\033[0m',
                    'high': '\033[93m高\033[0m',
                    'medium': '\033[93m中\033[0m',
                    'low': '\033[92m低\033[0m',
                }.get(v.severity.lower(), v.severity)
                print(f"  {i}. [{sev_display}] {v.rule_id}")
                print(f"     描述: {v.description}")
                if v.suggestion:
                    print(f"     建议: {v.suggestion}")
        else:
            print("\n未发现规则违规")

        # JSON output
        if args.json:
            print("\n---JSON---")
            print(json.dumps(violation_set.to_dict(), ensure_ascii=False, indent=2))

        return 0 if not violation_set.has_violations() else 1

    except Exception as e:
        print(f"错误: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        return 2


def cmd_model_info(args: argparse.Namespace) -> int:
    """Handle model-info command - display model information."""
    try:
        predictor = PrescriptionPredictor(
            model_path=args.model,
            config_dir=args.config,
            data_dir=args.data,
        )
        predictor.load_components()

        info = predictor.get_model_info()

        print("\n" + "=" * 60)
        print("模型信息")
        print("=" * 60)
        print(f"模型已加载: {'是' if info['model_loaded'] else '否'}")

        if 'model' in info:
            model_info = info['model']
            print(f"训练样本数: {model_info.get('n_samples', 'N/A')}")
            print(f"特征数: {model_info.get('n_features', 'N/A')}")
            print(f"训练日期: {model_info.get('training_date', 'N/A')}")

        print(f"\n组件状态:")
        for component, ready in info.get('components_ready', {}).items():
            status = '\033[92m已就绪\033[0m' if ready else '\033[91m未就绪\033[0m'
            print(f"  {component}: {status}")

        if 'rule_summary' in info:
            print(f"\n规则摘要:")
            for key, value in info['rule_summary'].items():
                print(f"  {key}: {value}")

        # JSON output
        if args.json:
            print("\n---JSON---")
            print(json.dumps(info, ensure_ascii=False, indent=2))

        return 0

    except Exception as e:
        print(f"错误: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        return 2


def main(argv: Optional[List[str]] = None) -> int:
    """Main entry point for CLI."""
    parser = argparse.ArgumentParser(
        prog='prescription-violation',
        description='药师处方违规概率贝叶斯反推与合规建议系统',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  %(prog)s predict data/examples/prescription_normal.json
  %(prog)s predict data/examples/prescription_violation_dosage.json --verbose
  %(prog)s batch data/prescriptions.csv --output results.json
  %(prog)s rules-check data/examples/prescription_violation_interaction.json
  %(prog)s model-info

详细文档: https://github.com/your-repo/prescription-violation-bayes
        """
    )

    # Global options
    parser.add_argument('--model', '-m', default='model/prescription_model.pkl',
                        help='模型文件路径 (默认: model/prescription_model.pkl)')
    parser.add_argument('--config', '-c', default='config',
                        help='配置目录路径 (默认: config)')
    parser.add_argument('--data', '-d', default='data',
                        help='数据目录路径 (默认: data)')
    parser.add_argument('--json', '-j', action='store_true',
                        help='以JSON格式输出结果')
    parser.add_argument('--verbose', '-v', action='store_true',
                        help='显示详细输出')

    # Subcommands
    subparsers = parser.add_subparsers(dest='command', help='可用命令')

    # predict command
    predict_parser = subparsers.add_parser('predict', help='单处方预测')
    predict_parser.add_argument('prescription', help='处方JSON文件路径，或使用 "-" 从 stdin 读取')
    predict_parser.add_argument('--output', '-o', help='结果输出文件路径')

    # batch command
    batch_parser = subparsers.add_parser('batch', help='批量预测')
    batch_parser.add_argument('file', help='处方数据文件路径 (CSV/JSON)')
    batch_parser.add_argument('--output', '-o', help='结果输出文件路径')
    batch_parser.add_argument('--high-risk-only', action='store_true',
                              help='仅返回高风险处方')

    # rules-check command
    rules_parser = subparsers.add_parser('rules-check', help='规则检查')
    rules_parser.add_argument('prescription', help='处方JSON文件路径，或使用 "-" 从 stdin 读取')

    # model-info command
    info_parser = subparsers.add_parser('model-info', help='查看模型信息')

    args = parser.parse_args(argv)

    if args.command is None:
        parser.print_help()
        return 0

    # Route to appropriate command handler
    if args.command == 'predict':
        return cmd_predict(args)
    elif args.command == 'batch':
        return cmd_batch(args)
    elif args.command == 'rules-check':
        return cmd_rules_check(args)
    elif args.command == 'model-info':
        return cmd_model_info(args)
    else:
        parser.print_help()
        return 0


if __name__ == '__main__':
    sys.exit(main())