/**
 * report 命令 - 报告生成
 */
import { Command } from 'commander';
import chalk from 'chalk';
import fs from 'fs';
import path from 'path';

export const reportCommand = new Command('report')
  .description('报告生成 - 生成 HTML/Text 格式的处方违规报告')
  .option('-i, --input <path>', '预测结果 JSON 文件')
  .option('-o, --output <path>', '输出报告路径')
  .option('-t, --type <type>', '报告类型 (html|text)', 'html')
  .option('--template <path>', 'HTML 报告模板路径')
  .option('-v, --verbose', '详细输出')
  .action(async (options) => {
    try {
      if (!options.input) {
        console.error(chalk.red('错误: 请提供预测结果文件 (--input)'));
        process.exit(1);
      }

      if (!fs.existsSync(options.input)) {
        console.error(chalk.red(`错误: 输入文件不存在: ${options.input}`));
        process.exit(1);
      }

      const data = JSON.parse(fs.readFileSync(options.input, 'utf-8'));
      const reportType = options.type || 'html';

      if (options.verbose) {
        console.log(chalk.blue(`生成 ${reportType} 报告...`));
      }

      if (reportType === 'html') {
        const htmlContent = generateHtmlReport(data, options.template);
        const outputPath = options.output || 'prescription_report.html';
        fs.writeFileSync(outputPath, htmlContent);
        console.log(chalk.green(`HTML 报告已生成: ${outputPath}`));
      } else {
        const textContent = generateTextReport(data);
        const outputPath = options.output || 'prescription_report.txt';
        fs.writeFileSync(outputPath, textContent);
        console.log(chalk.green(`文本报告已生成: ${outputPath}`));
      }

    } catch (error: any) {
      console.error(chalk.red('报告生成失败:'), error.message);
      process.exit(1);
    }
  });

function generateHtmlReport(data: any, templatePath?: string): string {
  // 默认 HTML 模板
  const defaultTemplate = `
<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>处方违规预测报告</title>
  <style>
    body { font-family: "Microsoft YaHei", Arial, sans-serif; margin: 40px; background: #f5f5f5; }
    .container { max-width: 800px; margin: 0 auto; background: white; padding: 30px; border-radius: 8px; box-shadow: 0 2px 8px rgba(0,0,0,0.1); }
    h1 { color: #333; border-bottom: 2px solid #4CAF50; padding-bottom: 10px; }
    .probability { font-size: 48px; font-weight: bold; text-align: center; padding: 30px; }
    .probability.high { color: #f44336; }
    .probability.medium { color: #ff9800; }
    .probability.low { color: #4CAF50; }
    .violations { background: #fff3cd; border: 1px solid #ffc107; border-radius: 4px; padding: 15px; margin: 15px 0; }
    .violation-item { margin: 10px 0; padding: 10px; background: white; border-left: 3px solid #ffc107; }
    .advice { background: #d4edda; border: 1px solid #28a745; border-radius: 4px; padding: 15px; margin: 15px 0; }
    .footer { text-align: center; color: #666; margin-top: 30px; font-size: 12px; }
  </style>
</head>
<body>
  <div class="container">
    <h1>处方违规预测报告</h1>
    <div class="probability {{probabilityClass}}">{{probability}}%</div>
    <div class="violations">
      <h3>⚠️ 违规规则</h3>
      {{violations}}
    </div>
    <div class="advice">
      <h3>✅ 合规建议</h3>
      {{advice}}
    </div>
    <div class="footer">
      <p>生成时间: {{timestamp}}</p>
      <p>药师处方违规概率贝叶斯反推与合规建议系统</p>
    </div>
  </div>
</body>
</html>
  `.trim();

  const template = templatePath && fs.existsSync(templatePath)
    ? fs.readFileSync(templatePath, 'utf-8')
    : defaultTemplate;

  const probability = data.violation_probability || data.probability || 0;
  const probabilityPercent = (probability * 100).toFixed(1);
  const probabilityClass = probability > 0.7 ? 'high' : probability > 0.4 ? 'medium' : 'low';

  const violationsHtml = Array.isArray(data.violations) && data.violations.length > 0
    ? data.violations.map((v: any) => `
        <div class="violation-item">
          <strong>${v.rule_id}</strong>: ${v.description}<br>
          <small>建议: ${v.suggestion || '无'}</small>
        </div>
      `).join('')
    : '<p>未发现违规</p>';

  const adviceHtml = data.compliance_advice
    ? `<p>${data.compliance_advice}</p>`
    : '<p>无需建议</p>';

  return template
    .replace('{{probability}}', probabilityPercent)
    .replace('{{probabilityClass}}', probabilityClass)
    .replace('{{violations}}', violationsHtml)
    .replace('{{advice}}', adviceHtml)
    .replace('{{timestamp}}', new Date().toLocaleString('zh-CN'));
}

function generateTextReport(data: any): string {
  const probability = data.violation_probability || data.probability || 0;
  const probabilityPercent = (probability * 100).toFixed(1);

  let report = '======================================\n';
  report += '      处方违规预测报告\n';
  report += '======================================\n\n';
  report += `违规概率: ${probabilityPercent}%\n\n`;

  if (data.violations && data.violations.length > 0) {
    report += '违规规则:\n';
    data.violations.forEach((v: any, i: number) => {
      report += `  ${i + 1}. [${v.rule_id}] ${v.description}\n`;
      if (v.suggestion) {
        report += `     建议: ${v.suggestion}\n`;
      }
    });
  } else {
    report += '违规规则: 未发现\n';
  }

  report += '\n合规建议:\n';
  report += `  ${data.compliance_advice || '无需建议'}\n`;

  report += '\n======================================\n';
  report += `生成时间: ${new Date().toLocaleString('zh-CN')}\n`;

  return report;
}
