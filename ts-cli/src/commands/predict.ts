/**
 * predict 命令 - 单处方预测
 */
import { Command } from 'commander';
import chalk from 'chalk';
import axios from 'axios';

export const predictCommand = new Command('predict')
  .description('单处方预测 - 计算处方违规概率并生成合规建议')
  .option('-p, --prescription <json>', '处方 JSON 数据')
  .option('-f, --file <path>', '处方 JSON 文件路径')
  .option('--api <url>', 'Python API 服务器地址', 'http://localhost:8000')
  .option('--json', 'JSON 格式输出')
  .option('-v, --verbose', '详细输出')
  .action(async (options) => {
    try {
      // 获取处方数据
      let prescriptionData = options.prescription;

      if (options.file) {
        const fs = await import('fs');
        prescriptionData = fs.readFileSync(options.file, 'utf-8');
      }

      if (!prescriptionData) {
        console.error(chalk.red('错误: 请提供处方数据（--prescription 或 --file）'));
        process.exit(1);
      }

      // 解析处方
      const prescription = JSON.parse(prescriptionData);

      if (options.verbose) {
        console.log(chalk.blue('发送预测请求...'));
        console.log(chalk.gray(JSON.stringify(prescription, null, 2)));
      }

      // 调用 Python API
      const response = await axios.post(`${options.api}/predict`, prescription);

      // 输出结果
      if (options.json) {
        console.log(JSON.stringify(response.data, null, 2));
      } else {
        displayPredictionResult(response.data);
      }
    } catch (error: any) {
      if (error.code === 'ECONNREFUSED') {
        console.error(chalk.red('错误: 无法连接到 Python API 服务器'));
        console.error(chalk.yellow('请确保 Python API 服务器正在运行 (python -m src.api.fastapi_server)'));
      } else {
        console.error(chalk.red('预测失败:'), error.message);
      }
      process.exit(1);
    }
  });

function displayPredictionResult(result: any) {
  const probability = result.violation_probability || result.probability;
  const probabilityPercent = (probability * 100).toFixed(1);

  // 概率颜色
  const probabilityColor = probability > 0.7 ? 'red' : probability > 0.4 ? 'yellow' : 'green';

  console.log(chalk.bold('\n========== 预测结果 ==========\n'));
  console.log(chalk`违规概率: {${probabilityColor} ${probabilityPercent}%}`);

  if (result.violations && result.violations.length > 0) {
    console.log(chalk.red('\n违规规则:'));
    result.violations.forEach((v: any, i: number) => {
      console.log(chalk`  {red ${i + 1}.} ${v.rule_id} - ${v.description}`);
      if (v.suggestion) {
        console.log(chalk`     {yellow 建议:} ${v.suggestion}`);
      }
    });
  }

  if (result.compliance_advice) {
    console.log(chalk.green('\n合规建议:'));
    console.log(chalk`  ${result.compliance_advice}`);
  }

  console.log(chalk.bold('\n=============================\n'));
}
