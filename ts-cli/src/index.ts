#!/usr/bin/env node

/**
 * 药师处方违规概率贝叶斯反推与合规建议系统
 * TypeScript CLI 入口
 */

import { Command } from 'commander';
import chalk from 'chalk';
import { predictCommand } from './commands/predict';
import { batchCommand } from './commands/batch';
import { reportCommand } from './commands/report';
import { configCommand } from './commands/config';

const program = new Command();

program
  .name('rxcheck')
  .description('药师处方违规概率贝叶斯反推与合规建议系统 CLI')
  .version('1.0.0');

// 注册子命令
program.addCommand(predictCommand);
program.addCommand(batchCommand);
program.addCommand(reportCommand);
program.addCommand(configCommand);

// 全局选项
program.option('-v, --verbose', '显示详细输出', false);
program.option('--json', 'JSON 格式输出', false);

// 错误处理
program.on('command:*', () => {
  console.error(chalk.red('错误: 无效的命令'));
  console.error(chalk.yellow('使用 --help 查看可用命令'));
  process.exit(1);
});

program.parse(process.argv);

// 显示帮助信息（无参数时）
if (!process.argv.slice(2).length) {
  program.outputHelp();
}
