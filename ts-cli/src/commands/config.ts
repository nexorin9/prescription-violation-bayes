/**
 * config 命令 - 配置管理
 */
import { Command } from 'commander';
import chalk from 'chalk';
import fs from 'fs';
import path from 'path';

const CONFIG_FILE = path.join(__dirname, '../../config.json');

interface Config {
  apiUrl: string;
  timeout: number;
  outputFormat: 'json' | 'text' | 'html';
  logLevel: 'error' | 'warn' | 'info' | 'debug';
  theme: 'light' | 'dark';
}

const defaultConfig: Config = {
  apiUrl: 'http://localhost:8000',
  timeout: 30000,
  outputFormat: 'text',
  logLevel: 'info',
  theme: 'light'
};

export const configCommand = new Command('config')
  .description('配置管理 - 查看和修改 CLI 配置')
  .option('-g, --get [key]', '获取配置项值')
  .option('-s, --set <key=value>', '设置配置项值')
  .option('-l, --list', '列出所有配置')
  .option('-r, --reset', '重置为默认配置')
  .option('--json', 'JSON 格式输出')
  .action(async (options) => {
    try {
      // 加载配置
      const config = loadConfig();

      if (options.reset) {
        saveConfig(defaultConfig);
        console.log(chalk.green('配置已重置为默认值'));
        return;
      }

      if (options.list) {
        if (options.json) {
          console.log(JSON.stringify(config, null, 2));
        } else {
          console.log(chalk.bold('\n========== CLI 配置 ==========\n'));
          Object.entries(config).forEach(([key, value]) => {
            console.log(chalk`{blue ${key}:} ${value}`);
          });
          console.log(chalk.bold('\n================================\n'));
        }
        return;
      }

      if (options.get) {
        const key = options.get as string;
        if (key in config) {
          if (options.json) {
            console.log(JSON.stringify({ [key]: config[key as keyof Config] }));
          } else {
            console.log(chalk`{blue ${key}:} ${config[key as keyof Config]}`);
          }
        } else {
          console.error(chalk.red(`错误: 配置项 '${key}' 不存在`));
          process.exit(1);
        }
        return;
      }

      if (options.set) {
        const [key, value] = options.set.split('=');
        if (!(key in config)) {
          console.error(chalk.red(`错误: 配置项 '${key}' 不存在`));
          process.exit(1);
        }

        // 类型转换
        const configKey = key as keyof Config;

        if (configKey === 'timeout') {
          const parsed = parseInt(value, 10);
          if (isNaN(parsed)) {
            console.error(chalk.red('错误: timeout 必须是数字'));
            process.exit(1);
          }
          config[configKey] = parsed;
        } else if (configKey === 'outputFormat') {
          const validFormats = ['json', 'text', 'html'] as const;
          if (!validFormats.includes(value as any)) {
            console.error(chalk.red('错误: outputFormat 必须是 json/text/html 之一'));
            process.exit(1);
          }
          config[configKey] = value as 'json' | 'text' | 'html';
        } else if (configKey === 'logLevel') {
          const validLevels = ['error', 'warn', 'info', 'debug'] as const;
          if (!validLevels.includes(value as any)) {
            console.error(chalk.red('错误: logLevel 必须是 error/warn/info/debug 之一'));
            process.exit(1);
          }
          config[configKey] = value as 'error' | 'warn' | 'info' | 'debug';
        } else if (configKey === 'theme') {
          const validThemes = ['light', 'dark'] as const;
          if (!validThemes.includes(value as any)) {
            console.error(chalk.red('错误: theme 必须是 light/dark 之一'));
            process.exit(1);
          }
          config[configKey] = value as 'light' | 'dark';
        } else {
          // apiUrl is a string
          config[configKey] = value;
        }
        saveConfig(config);
        console.log(chalk.green(`配置项 '${key}' 已更新为 '${value}'`));
        return;
      }

      // 无参数时显示帮助
      configCommand.outputHelp();

    } catch (error: any) {
      console.error(chalk.red('配置操作失败:'), error.message);
      process.exit(1);
    }
  });

function loadConfig(): Config {
  try {
    if (fs.existsSync(CONFIG_FILE)) {
      const content = fs.readFileSync(CONFIG_FILE, 'utf-8');
      return { ...defaultConfig, ...JSON.parse(content) };
    }
  } catch (error) {
    // 忽略错误，返回默认配置
  }
  return { ...defaultConfig };
}

function saveConfig(config: Config): void {
  const configDir = path.dirname(CONFIG_FILE);
  if (!fs.existsSync(configDir)) {
    fs.mkdirSync(configDir, { recursive: true });
  }
  fs.writeFileSync(CONFIG_FILE, JSON.stringify(config, null, 2), 'utf-8');
}
