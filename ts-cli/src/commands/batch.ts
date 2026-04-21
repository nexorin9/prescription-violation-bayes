/**
 * batch 命令 - 批量预测
 */
import { Command } from 'commander';
import chalk from 'chalk';
import axios from 'axios';
import fs from 'fs';
import path from 'path';

export const batchCommand = new Command('batch')
  .description('批量预测 - 从 CSV/JSON 文件批量读取处方进行预测')
  .option('-i, --input <path>', '输入文件路径 (CSV/JSON)')
  .option('-o, --output <path>', '输出报告文件路径')
  .option('--api <url>', 'Python API 服务器地址', 'http://localhost:8000')
  .option('--json', 'JSON 格式输出')
  .option('--summary', '只显示汇总')
  .option('-v, --verbose', '详细输出')
  .action(async (options) => {
    try {
      if (!options.input) {
        console.error(chalk.red('错误: 请提供输入文件路径 (--input)'));
        process.exit(1);
      }

      if (!fs.existsSync(options.input)) {
        console.error(chalk.red(`错误: 输入文件不存在: ${options.input}`));
        process.exit(1);
      }

      const fileExt = path.extname(options.input).toLowerCase();

      if (options.verbose) {
        console.log(chalk.blue(`读取文件: ${options.input}`));
      }

      let prescriptions: any[] = [];

      if (fileExt === '.json') {
        const content = fs.readFileSync(options.input, 'utf-8');
        prescriptions = JSON.parse(content);
        if (!Array.isArray(prescriptions)) {
          prescriptions = [prescriptions];
        }
      } else if (fileExt === '.csv') {
        // CSV 解析
        const content = fs.readFileSync(options.input, 'utf-8');
        const lines = content.trim().split('\n');
        const headers = lines[0].split(',').map(h => h.trim());

        for (let i = 1; i < lines.length; i++) {
          const values = lines[i].split(',').map(v => v.trim());
          const obj: any = {};
          headers.forEach((h, idx) => {
            obj[h] = values[idx];
          });
          prescriptions.push(obj);
        }
      } else {
        console.error(chalk.red('错误: 不支持的文件格式，请使用 CSV 或 JSON'));
        process.exit(1);
      }

      console.log(chalk.blue(`\n开始批量预测: ${prescriptions.length} 条处方\n`));

      // 批量调用 API
      const results: any[] = [];
      let completed = 0;
      let violationCount = 0;

      for (const prescription of prescriptions) {
        try {
          const response = await axios.post(`${options.api}/batch-predict`, prescription);
          results.push(response.data);

          const prob = response.data.violation_probability || response.data.probability;
          if (prob > 0.5) violationCount++;

          completed++;
          if (!options.summary) {
            process.stdout.write(chalk.green(`\r进度: ${completed}/${prescriptions.length}`));
          }
        } catch (error: any) {
          console.error(chalk.red(`\n处方 ${completed + 1} 预测失败:`), error.message);
          results.push({ error: error.message, prescription });
          completed++;
        }
      }

      console.log(chalk.green('\n\n批量预测完成!\n'));

      // 显示汇总
      const avgProbability = results
        .filter(r => !r.error)
        .reduce((sum, r) => sum + (r.violation_probability || r.probability || 0), 0) /
        results.filter(r => !r.error).length;

      console.log(chalk.bold('========== 批量汇总 ==========\n'));
      console.log(chalk`总处方数: {blue ${prescriptions.length}}`);
      console.log(chalk`预测成功: {green ${results.filter(r => !r.error).length}}`);
      console.log(chalk`预测失败: {red ${results.filter(r => r.error).length}}`);
      console.log(chalk`高风险处方: {red ${violationCount}}`);
      console.log(chalk`平均违规概率: {yellow ${(avgProbability * 100).toFixed(1)}%}`);

      // 保存结果
      if (options.output) {
        fs.writeFileSync(options.output, JSON.stringify(results, null, 2));
        console.log(chalk.green(`\n结果已保存到: ${options.output}`));
      }

      if (options.json) {
        console.log(JSON.stringify(results, null, 2));
      }

      console.log(chalk.bold('\n=============================\n'));

    } catch (error: any) {
      console.error(chalk.red('批量预测失败:'), error.message);
      process.exit(1);
    }
  });
