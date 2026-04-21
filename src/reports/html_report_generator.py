"""HTML Report Generator for Prescription Violation Analysis.

This module generates HTML reports from prediction results,
embedding CSS styles and rendering probability gauges.

Usage:
    generator = HTMLReportGenerator()
    html_content = generator.generate_single_report(prediction_result)
    generator.save_report(html_content, 'output.html')
"""

import json
import os
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime

# Handle imports for both package and standalone usage
if __name__ == "__main__" or __name__.startswith("src."):
    try:
        from .violation import Violation, ViolationSet
        from .compliance_advisor import ComplianceReport
    except ImportError:
        from src.engine.violation import Violation, ViolationSet
        from src.engine.compliance_advisor import ComplianceReport
else:
    from src.engine.violation import Violation, ViolationSet
    from src.engine.compliance_advisor import ComplianceReport


# Default CSS styles (embedded when template is not available)
DEFAULT_CSS = """
:root {
    --primary-color: #1a73e8;
    --primary-dark: #0d47a1;
    --success-color: #1e8e3e;
    --warning-color: #f9ab00;
    --danger-color: #c5221f;
    --bg-color: #f5f7fa;
    --card-bg: #ffffff;
    --text-primary: #333333;
    --text-secondary: #666666;
    --text-muted: #999999;
    --border-color: #e8f0fe;
}

* { margin: 0; padding: 0; box-sizing: border-box; }

body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", sans-serif;
    background: var(--bg-color);
    color: var(--text-primary);
    line-height: 1.6;
    padding: 20px;
}

.container { max-width: 1200px; margin: 0 auto; }

.header {
    background: linear-gradient(135deg, var(--primary-color) 0%, var(--primary-dark) 100%);
    color: white;
    padding: 30px;
    border-radius: 12px;
    margin-bottom: 24px;
    box-shadow: 0 4px 12px rgba(26, 115, 232, 0.3);
}

.header h1 { font-size: 28px; margin-bottom: 8px; }
.header .subtitle { opacity: 0.9; font-size: 14px; }

.grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 20px;
    margin-bottom: 20px;
}

.card {
    background: var(--card-bg);
    border-radius: 12px;
    padding: 24px;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.08);
}

.card-title {
    font-size: 16px;
    font-weight: 600;
    color: var(--primary-color);
    margin-bottom: 16px;
    padding-bottom: 12px;
    border-bottom: 2px solid var(--border-color);
}

.full-width { grid-column: 1 / -1; }

.gauge-container {
    display: flex;
    flex-direction: column;
    align-items: center;
    padding: 20px 0;
}

.gauge { position: relative; width: 200px; height: 200px; }

.gauge-bg {
    fill: none;
    stroke: var(--border-color);
    stroke-width: 20;
}

.gauge-fill {
    fill: none;
    stroke-width: 20;
    stroke-linecap: round;
    transform: rotate(-90deg);
    transform-origin: center;
    transition: stroke-dashoffset 1s ease-in-out, stroke 0.3s ease;
}

.gauge-text {
    position: absolute;
    top: 50%;
    left: 50%;
    transform: translate(-50%, -50%);
    text-align: center;
}

.gauge-value { font-size: 42px; font-weight: 700; color: var(--text-primary); }
.gauge-label { font-size: 14px; color: var(--text-secondary); margin-top: 4px; }
.gauge-legend { display: flex; justify-content: space-between; width: 100%; margin-top: 16px; font-size: 12px; color: var(--text-secondary); }

.risk-level {
    display: inline-block;
    padding: 4px 12px;
    border-radius: 20px;
    font-size: 14px;
    font-weight: 600;
    margin-top: 12px;
}

.risk-low { background: #e6f4ea; color: var(--success-color); }
.risk-medium { background: #fef7e0; color: #b06000; }
.risk-high { background: #fce8e6; color: var(--danger-color); }

.patient-info-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }

.info-item { display: flex; flex-direction: column; padding: 12px; background: #f8f9fa; border-radius: 8px; }
.info-label { font-size: 12px; color: var(--text-secondary); margin-bottom: 4px; }
.info-value { font-size: 16px; font-weight: 600; color: var(--text-primary); }

.violation-list { list-style: none; }

.violation-item {
    display: flex;
    align-items: flex-start;
    padding: 16px;
    margin-bottom: 12px;
    background: #f8f9fa;
    border-radius: 8px;
    border-left: 4px solid;
}

.violation-item.critical { border-left-color: var(--danger-color); }
.violation-item.warning { border-left-color: var(--warning-color); }
.violation-item.info { border-left-color: var(--primary-color); }

.violation-icon {
    width: 24px;
    height: 24px;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    margin-right: 12px;
    font-size: 14px;
    flex-shrink: 0;
}

.violation-icon.critical { background: #fce8e6; color: var(--danger-color); }
.violation-icon.warning { background: #fef7e0; color: var(--warning-color); }
.violation-icon.info { background: var(--border-color); color: var(--primary-color); }

.violation-content { flex: 1; }
.violation-title { font-weight: 600; color: var(--text-primary); margin-bottom: 4px; }
.violation-desc { font-size: 14px; color: var(--text-secondary); margin-bottom: 8px; }
.violation-meta { display: flex; gap: 16px; font-size: 12px; color: var(--text-muted); }

.no-violations { text-align: center; padding: 40px; color: var(--success-color); background: #e6f4ea; border-radius: 8px; }
.no-violations-icon { font-size: 48px; margin-bottom: 12px; }

.advice-list { list-style: none; }

.advice-item {
    padding: 16px;
    margin-bottom: 12px;
    background: linear-gradient(135deg, var(--border-color) 0%, #d2e3fc 100%);
    border-radius: 8px;
    border-left: 4px solid var(--primary-color);
}

.advice-header { display: flex; align-items: center; margin-bottom: 8px; }

.advice-icon {
    width: 24px;
    height: 24px;
    background: var(--primary-color);
    color: white;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 12px;
    margin-right: 8px;
}

.advice-title { font-weight: 600; color: var(--primary-color); }

.advice-probability {
    display: inline-block;
    padding: 2px 8px;
    background: white;
    border-radius: 4px;
    font-size: 12px;
    color: var(--success-color);
    font-weight: 600;
    margin-left: 8px;
}

.advice-content { font-size: 14px; color: var(--text-primary); margin-left: 32px; }

.advice-detail {
    font-size: 12px;
    color: var(--text-secondary);
    margin-top: 8px;
    margin-left: 32px;
    padding: 8px;
    background: rgba(255,255,255,0.6);
    border-radius: 4px;
}

.prescription-details { display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; }

.detail-item { padding: 16px; background: #f8f9fa; border-radius: 8px; text-align: center; }
.detail-label { font-size: 12px; color: var(--text-secondary); margin-bottom: 8px; }
.detail-value { font-size: 18px; font-weight: 600; color: var(--text-primary); }

.footer { text-align: center; margin-top: 24px; padding: 20px; color: var(--text-muted); font-size: 12px; }

@media print { body { background: white; } .card { box-shadow: none; border: 1px solid #e0e0e0; } }
@media (max-width: 768px) { .grid { grid-template-columns: 1fr; } .prescription-details { grid-template-columns: repeat(2, 1fr); } }

/* Batch report specific styles */
.batch-summary {
    background: var(--card-bg);
    border-radius: 12px;
    padding: 24px;
    margin-bottom: 20px;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.08);
}

.summary-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 16px;
    margin-top: 16px;
}

.summary-item {
    text-align: center;
    padding: 16px;
    background: #f8f9fa;
    border-radius: 8px;
}

.summary-value { font-size: 32px; font-weight: 700; color: var(--primary-color); }
.summary-label { font-size: 14px; color: var(--text-secondary); margin-top: 8px; }
.summary-value.danger { color: var(--danger-color); }
.summary-value.success { color: var(--success-color); }

.prescription-row {
    background: var(--card-bg);
    border-radius: 8px;
    padding: 16px;
    margin-bottom: 12px;
    box-shadow: 0 1px 4px rgba(0, 0, 0, 0.05);
    display: flex;
    align-items: center;
    gap: 16px;
}

.prescription-row:hover { box-shadow: 0 2px 8px rgba(0, 0, 0, 0.1); }

.rx-id { font-weight: 600; min-width: 120px; }
.rx-prob { font-size: 14px; }
.rx-prob.high { color: var(--danger-color); }
.rx-prob.medium { color: #b06000; }
.rx-prob.low { color: var(--success-color); }
.rx-status { margin-left: auto; }
"""


# HTML Template for single prescription report
SINGLE_REPORT_TEMPLATE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>处方违规风险评估报告</title>
    <style>
    {css}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>处方违规风险评估报告</h1>
            <div class="subtitle">生成时间: {report_time} | 报告编号: {report_id}</div>
        </div>

        <div class="grid">
            <!-- Probability Gauge -->
            <div class="card">
                <div class="card-title">违规概率评估</div>
                <div class="gauge-container">
                    <div class="gauge">
                        <svg viewBox="0 0 200 200">
                            <circle class="gauge-bg" cx="100" cy="100" r="80"/>
                            <circle class="gauge-fill" cx="100" cy="100" r="80"
                                stroke-dasharray="502.65" stroke-dashoffset="{gauge_offset}"
                                style="stroke: {gauge_color}"/>
                        </svg>
                        <div class="gauge-text">
                            <div class="gauge-value">{probability}%</div>
                            <div class="gauge-label">违规概率</div>
                        </div>
                    </div>
                    <span class="risk-level {risk_class}">{risk_text}</span>
                    <div class="gauge-legend">
                        <span>0%</span>
                        <span>50%</span>
                        <span>100%</span>
                    </div>
                </div>
            </div>

            <!-- Patient Info -->
            <div class="card">
                <div class="card-title">患者信息</div>
                <div class="patient-info-grid">
                    <div class="info-item">
                        <span class="info-label">患者ID</span>
                        <span class="info-value">{patient_id}</span>
                    </div>
                    <div class="info-item">
                        <span class="info-label">患者类型</span>
                        <span class="info-value">{patient_type}</span>
                    </div>
                    <div class="info-item">
                        <span class="info-label">年龄</span>
                        <span class="info-value">{patient_age}</span>
                    </div>
                    <div class="info-item">
                        <span class="info-label">性别</span>
                        <span class="info-value">{patient_gender}</span>
                    </div>
                </div>
            </div>

            <!-- Prescription Details -->
            <div class="card full-width">
                <div class="card-title">处方明细</div>
                <div class="prescription-details">
                    <div class="detail-item">
                        <div class="detail-label">处方编号</div>
                        <div class="detail-value">{prescription_id}</div>
                    </div>
                    <div class="detail-item">
                        <div class="detail-label">诊断</div>
                        <div class="detail-value">{diagnosis}</div>
                    </div>
                    <div class="detail-item">
                        <div class="detail-label">药品数量</div>
                        <div class="detail-value">{drug_count}</div>
                    </div>
                    <div class="detail-item">
                        <div class="detail-label">处方医师</div>
                        <div class="detail-value">{doctor}</div>
                    </div>
                </div>
            </div>

            <!-- Violation List -->
            <div class="card full-width">
                <div class="card-title">规则违规检测</div>
                <ul class="violation-list">
                    {violation_list}
                </ul>
            </div>

            <!-- Compliance Advice -->
            <div class="card full-width">
                <div class="card-title">合规建议</div>
                <ul class="advice-list">
                    {advice_list}
                </ul>
            </div>
        </div>

        <div class="footer">
            <p>本报告由药师处方违规概率贝叶斯反推与合规建议系统生成</p>
            <p>仅供辅助参考，实际用药决策请遵循医嘱和相关规定</p>
        </div>
    </div>
</body>
</html>
"""


# HTML Template for batch report
BATCH_REPORT_TEMPLATE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>批量处方违规风险评估报告</title>
    <style>
    {css}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>批量处方违规风险评估报告</h1>
            <div class="subtitle">生成时间: {report_time} | 报告总数: {total_count}</div>
        </div>

        <!-- Summary -->
        <div class="batch-summary">
            <div class="card-title">汇总统计</div>
            <div class="summary-grid">
                <div class="summary-item">
                    <div class="summary-value">{total_count}</div>
                    <div class="summary-label">处方总数</div>
                </div>
                <div class="summary-item">
                    <div class="summary-value danger">{high_risk_count}</div>
                    <div class="summary-label">高风险处方</div>
                </div>
                <div class="summary-item">
                    <div class="summary-value danger">{violation_count}</div>
                    <div class="summary-label">规则违规</div>
                </div>
                <div class="summary-item">
                    <div class="summary-value">{avg_probability}%</div>
                    <div class="summary-label">平均违规概率</div>
                </div>
            </div>
        </div>

        <!-- High Risk Prescriptions -->
        <div class="card full-width">
            <div class="card-title">高风险处方详情</div>
            {prescription_rows}
        </div>

        <div class="footer">
            <p>本报告由药师处方违规概率贝叶斯反推与合规建议系统生成</p>
            <p>仅供辅助参考，实际用药决策请遵循医嘱和相关规定</p>
        </div>
    </div>
</body>
</html>
"""


class HTMLReportGenerator:
    """Generator for HTML reports from prescription violation analysis results.

    This class generates self-contained HTML reports with embedded CSS styles,
    probability gauges, violation lists, and compliance advice.

    Usage:
        generator = HTMLReportGenerator()
        report = generator.generate_single_report(prediction_result)
        generator.save_report(report, 'report.html')

        # Batch report
        batch_report = generator.generate_batch_report(batch_result)
        generator.save_report(batch_report, 'batch_report.html')
    """

    def __init__(self, template_dir: str = "templates", css: Optional[str] = None):
        """Initialize the HTML report generator.

        Args:
            template_dir: Directory containing HTML templates.
            css: CSS styles to embed. If None, uses DEFAULT_CSS.
        """
        self.template_dir = Path(template_dir)
        self.css = css or DEFAULT_CSS

    def embed_styles(self, html_content: str) -> str:
        """Embed CSS styles into HTML content.

        Args:
            html_content: HTML content without styles.

        Returns:
            HTML content with embedded CSS.
        """
        if '<style>' in html_content:
            return html_content
        return html_content.replace('{css}', self.css)

    def render_gauge(self, probability: float) -> Dict[str, Any]:
        """Calculate gauge rendering parameters.

        Args:
            probability: Violation probability (0-100).

        Returns:
            Dictionary with gauge_offset, gauge_color, risk_class, risk_text.
        """
        circumference = 2 * 3.14159 * 80  # 502.65
        offset = circumference - (probability / 100) * circumference

        if probability < 30:
            color = '#1e8e3e'  # green
            risk_class = 'risk-low'
            risk_text = '低风险'
        elif probability < 60:
            color = '#f9ab00'  # yellow
            risk_class = 'risk-medium'
            risk_text = '中风险'
        else:
            color = '#c5221f'  # red
            risk_class = 'risk-high'
            risk_text = '高风险'

        return {
            'gauge_offset': f'{offset:.2f}',
            'gauge_color': color,
            'risk_class': risk_class,
            'risk_text': risk_text,
        }

    def generate_violation_list_html(self, violations: List[Violation]) -> str:
        """Generate HTML for violation list.

        Args:
            violations: List of Violation objects.

        Returns:
            HTML string for violation list.
        """
        if not violations:
            return '''
                <li class="no-violations">
                    <div class="no-violations-icon">&#10004;</div>
                    <div>未检测到违规项</div>
                </li>
            '''

        items = []
        for v in violations:
            severity_class = 'critical' if v.severity.lower() == 'critical' else \
                           'warning' if v.severity.lower() in ('high', 'medium') else 'info'
            icon = '!' if severity_class in ('critical', 'warning') else 'i'

            items.append(f'''
                <li class="violation-item {severity_class}">
                    <span class="violation-icon {severity_class}">{icon}</span>
                    <div class="violation-content">
                        <div class="violation-title">{v.rule_id}: {v.description}</div>
                        <div class="violation-meta">
                            <span>规则ID: {v.rule_id}</span>
                            <span>严重程度: {v.severity}</span>
                        </div>
                    </div>
                </li>
            ''')

        return ''.join(items)

    def generate_advice_list_html(self, compliance_report: Optional[ComplianceReport],
                                  violations: List[Violation]) -> str:
        """Generate HTML for compliance advice list.

        Args:
            compliance_report: ComplianceReport object.
            violations: List of violations.

        Returns:
            HTML string for advice list.
        """
        if not violations and (not compliance_report or not compliance_report.modifications):
            return '''
                <li class="advice-item">
                    <div class="advice-header">
                        <span class="advice-icon">&#10004;</span>
                        <span class="advice-title">处方合规</span>
                    </div>
                    <div class="advice-content">当前处方未检测到违规项，建议正常发药。</div>
                </li>
            '''

        items = []

        # Add compliance report modifications
        if compliance_report and compliance_report.modifications:
            for mod in compliance_report.modifications[:5]:
                prob_display = f"概率提升至 {mod.probability_improvement:.1%}" if mod.probability_improvement else ''
                items.append(f'''
                    <li class="advice-item">
                        <div class="advice-header">
                            <span class="advice-icon">!</span>
                            <span class="advice-title">{mod.action or '建议改动'}</span>
                            {f'<span class="advice-probability">{prob_display}</span>' if prob_display else ''}
                        </div>
                        <div class="advice-content">{mod.description}</div>
                        {f'<div class="advice-detail">{mod.details}</div>' if mod.details else ''}
                    </li>
                ''')
        elif violations:
            # Generic advice based on violations
            for v in violations[:5]:
                items.append(f'''
                    <li class="advice-item">
                        <div class="advice-header">
                            <span class="advice-icon">!</span>
                            <span class="advice-title">处理{v.severity}级违规</span>
                        </div>
                        <div class="advice-content">{v.recommendation or '请检查处方是否符合医保审核规则'}</div>
                    </li>
                ''')

        return ''.join(items) if items else '''
            <li class="advice-item">
                <div class="advice-header">
                    <span class="advice-icon">&#10004;</span>
                    <span class="advice-title">处方合规</span>
                </div>
                <div class="advice-content">当前处方未检测到违规项，建议正常发药。</div>
            </li>
        '''

    def generate_single_report(self, prediction_result: Any) -> str:
        """Generate HTML report for a single prescription.

        Args:
            prediction_result: PredictionResult object or dict with prediction data.

        Returns:
            HTML string for single prescription report.
        """
        # Convert to dict if object
        if hasattr(prediction_result, 'to_dict'):
            data = prediction_result.to_dict()
        elif isinstance(prediction_result, dict):
            data = prediction_result
        else:
            raise ValueError("prediction_result must be PredictionResult object or dict")

        # Extract data
        prob = data.get('violation_probability', 0) * 100
        prescription_id = data.get('prescription_id', 'N/A')
        violations = data.get('rule_violations', [])
        compliance_report = data.get('compliance_report')

        # Patient and prescription info (from additional_data or defaults)
        additional = data.get('additional_data', {})
        patient_id = additional.get('patient_id', data.get('patient_id', 'N/A'))
        patient_type = additional.get('patient_type', data.get('patient_type', '门诊'))
        patient_age = additional.get('patient_age', data.get('patient_age', 'N/A'))
        patient_gender = additional.get('patient_gender', data.get('patient_gender', 'N/A'))
        diagnosis = additional.get('diagnosis', data.get('diagnosis', 'N/A'))
        drug_count = additional.get('drug_count', data.get('drug_count', len(data.get('drugs', []))))
        doctor = additional.get('doctor', data.get('doctor', 'N/A'))

        # Render gauge
        gauge = self.render_gauge(prob)

        # Generate violation list
        violation_list_html = ''
        if violations:
            viol_objs = []
            for v in violations:
                if isinstance(v, dict):
                    viol_objs.append(Violation(
                        rule_id=v.get('rule_id', ''),
                        rule_type=v.get('rule_type', ''),
                        severity=v.get('severity', 'info'),
                        description=v.get('description', ''),
                        recommendation=v.get('recommendation', v.get('suggestion', ''))
                    ))
                else:
                    viol_objs.append(v)
            violation_list_html = self.generate_violation_list_html(viol_objs)
        else:
            violation_list_html = self.generate_violation_list_html([])

        # Generate advice list (use viol_objs if violations else [])
        advice_list_html = self.generate_advice_list_html(None, viol_objs if violations else [])

        # Format patient gender
        gender_map = {'M': '男', 'F': '女', 'male': '男', 'female': '女'}
        patient_gender = gender_map.get(str(patient_gender), str(patient_gender))

        # Format patient type
        type_map = {'outpatient': '门诊', 'inpatient': '住院', 'emergency': '急诊'}
        patient_type = type_map.get(str(patient_type).lower(), str(patient_type))

        # Report metadata
        now = datetime.now()
        report_time = now.strftime('%Y-%m-%d %H:%M:%S')
        report_id = f'RPT-{now.strftime("%Y%m%d%H%M%S")}-{prescription_id}'

        # Fill template
        html = SINGLE_REPORT_TEMPLATE.format(
            css='{css}',  # Placeholder for embed_styles
            report_time=report_time,
            report_id=report_id,
            probability=f'{prob:.1f}',
            gauge_offset=gauge['gauge_offset'],
            gauge_color=gauge['gauge_color'],
            risk_class=gauge['risk_class'],
            risk_text=gauge['risk_text'],
            patient_id=patient_id,
            patient_type=patient_type,
            patient_age=f'{patient_age}岁' if str(patient_age).isdigit() else str(patient_age),
            patient_gender=patient_gender,
            prescription_id=prescription_id,
            diagnosis=diagnosis if diagnosis else 'N/A',
            drug_count=drug_count if isinstance(drug_count, int) else str(drug_count),
            doctor=doctor,
            violation_list=violation_list_html,
            advice_list=advice_list_html,
        )

        # Embed styles
        return self.embed_styles(html)

    def generate_batch_report(self, batch_result: Any, high_risk_only: bool = True) -> str:
        """Generate HTML report for batch predictions.

        Args:
            batch_result: BatchPredictionResult object or dict with batch data.
            high_risk_only: If True, only show high-risk prescriptions.

        Returns:
            HTML string for batch report.
        """
        # Convert to dict if object
        if hasattr(batch_result, 'to_dict'):
            data = batch_result.to_dict()
        elif isinstance(batch_result, dict):
            data = batch_result
        else:
            raise ValueError("batch_result must be BatchPredictionResult object or dict")

        total = data.get('total_count', 0)
        high_risk = data.get('high_risk_count', 0)
        violations = data.get('violation_count', 0)
        results = data.get('results', [])
        summary = data.get('summary', {})

        avg_prob = summary.get('avg_violation_probability', 0) * 100

        # Filter to high risk only if requested
        if high_risk_only:
            results = [r for r in results if r.get('is_high_risk', False)]

        # Generate prescription rows
        rows = []
        for r in results[:50]:  # Limit to 50 for performance
            prob = r.get('violation_probability', 0) * 100
            rx_id = r.get('prescription_id', 'N/A')
            has_violations = r.get('has_violations', False)

            if prob < 30:
                prob_class = 'low'
            elif prob < 60:
                prob_class = 'medium'
            else:
                prob_class = 'high'

            status = '有违规' if has_violations else '合规'
            rows.append(f'''
                <div class="prescription-row">
                    <span class="rx-id">{rx_id}</span>
                    <span class="rx-prob {prob_class}">违规概率: {prob:.1f}%</span>
                    <span class="rx-status">{'⚠️ ' + status if has_violations else '✓ ' + status}</span>
                </div>
            ''')

        prescription_rows_html = ''.join(rows) if rows else '<p style="padding: 20px; text-align: center; color: #666;">未发现高风险处方</p>'

        # Report metadata
        now = datetime.now()
        report_time = now.strftime('%Y-%m-%d %H:%M:%S')

        # Fill template
        html = BATCH_REPORT_TEMPLATE.format(
            css='{css}',  # Placeholder for embed_styles
            report_time=report_time,
            total_count=total,
            high_risk_count=high_risk,
            violation_count=violations,
            avg_probability=f'{avg_prob:.1f}',
            prescription_rows=prescription_rows_html,
        )

        # Embed styles
        return self.embed_styles(html)

    def save_report(self, html_content: str, output_path: str) -> None:
        """Save HTML report to file.

        Args:
            html_content: HTML content to save.
            output_path: Path to output file.
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(html_content)

    def generate_and_save_single(self, prediction_result: Any, output_path: str) -> None:
        """Generate and save single prescription report.

        Args:
            prediction_result: PredictionResult object or dict.
            output_path: Path to output file.
        """
        report = self.generate_single_report(prediction_result)
        self.save_report(report, output_path)

    def generate_and_save_batch(self, batch_result: Any, output_path: str,
                                high_risk_only: bool = True) -> None:
        """Generate and save batch report.

        Args:
            batch_result: BatchPredictionResult object or dict.
            output_path: Path to output file.
            high_risk_only: If True, only show high-risk prescriptions.
        """
        report = self.generate_batch_report(batch_result, high_risk_only)
        self.save_report(report, output_path)


def main():
    """CLI for generating HTML reports."""
    import argparse
    import sys

    parser = argparse.ArgumentParser(description='Generate HTML reports from prescription violation predictions')
    parser.add_argument('--input', '-i', required=True, help='Input JSON file with prediction results')
    parser.add_argument('--output', '-o', required=True, help='Output HTML file path')
    parser.add_argument('--batch', action='store_true', help='Treat input as batch results')
    parser.add_argument('--template-dir', default='templates', help='Template directory')

    args = parser.parse_args()

    # Load input
    with open(args.input, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # Generate report
    generator = HTMLReportGenerator(template_dir=args.template_dir)

    if args.batch:
        report = generator.generate_batch_report(data)
    else:
        report = generator.generate_single_report(data)

    # Save
    generator.save_report(report, args.output)
    print(f"Report saved to: {args.output}")


if __name__ == '__main__':
    main()
