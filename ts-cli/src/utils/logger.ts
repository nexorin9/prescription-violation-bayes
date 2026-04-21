/**
 * 日志工具模块
 * 提供分级日志记录功能
 */

export enum LogLevel {
  DEBUG = 0,
  INFO = 1,
  WARN = 2,
  ERROR = 3,
  NONE = 4,
}

export interface LoggerConfig {
  level: LogLevel;
  prefix?: string;
  timestamp?: boolean;
}

const DEFAULT_CONFIG: LoggerConfig = {
  level: LogLevel.INFO,
  prefix: '',
  timestamp: true,
};

export class Logger {
  private config: LoggerConfig;
  private static instance: Logger;

  constructor(config: Partial<LoggerConfig> = {}) {
    this.config = { ...DEFAULT_CONFIG, ...config };
  }

  static getInstance(config?: Partial<LoggerConfig>): Logger {
    if (!Logger.instance) {
      Logger.instance = new Logger(config);
    }
    return Logger.instance;
  }

  static resetInstance(): void {
    Logger.instance = new Logger();
  }

  setLevel(level: LogLevel): void {
    this.config.level = level;
  }

  setPrefix(prefix: string): void {
    this.config.prefix = prefix;
  }

  private formatMessage(level: string, message: string): string {
    const parts: string[] = [];
    if (this.config.timestamp) {
      parts.push(`[${new Date().toISOString()}]`);
    }
    parts.push(`[${level}]`);
    if (this.config.prefix) {
      parts.push(`[${this.config.prefix}]`);
    }
    parts.push(message);
    return parts.join(' ');
  }

  debug(message: string, ...args: any[]): void {
    if (this.config.level <= LogLevel.DEBUG) {
      console.debug(this.formatMessage('DEBUG', message), ...args);
    }
  }

  info(message: string, ...args: any[]): void {
    if (this.config.level <= LogLevel.INFO) {
      console.info(this.formatMessage('INFO', message), ...args);
    }
  }

  warn(message: string, ...args: any[]): void {
    if (this.config.level <= LogLevel.WARN) {
      console.warn(this.formatMessage('WARN', message), ...args);
    }
  }

  error(message: string, ...args: any[]): void {
    if (this.config.level <= LogLevel.ERROR) {
      console.error(this.formatMessage('ERROR', message), ...args);
    }
  }

  /**
   * 记录预测结果
   */
  logPrediction(prescriptionId: string, probability: number, success: boolean): void {
    const status = success ? 'SUCCESS' : 'FAILED';
    this.info(`[PREDICTION] ${status} - ID: ${prescriptionId}, Probability: ${(probability * 100).toFixed(1)}%`);
  }

  /**
   * 记录 API 调用
   */
  logApiCall(endpoint: string, method: string, statusCode: number, duration?: number): void {
    const durationStr = duration ? ` (${duration}ms)` : '';
    this.info(`[API] ${method} ${endpoint} - ${statusCode}${durationStr}`);
  }

  /**
   * 记录错误
   */
  logError(context: string, error: unknown): void {
    const errorMessage = error instanceof Error ? error.message : String(error);
    this.error(`[ERROR] ${context}: ${errorMessage}`);
  }
}

export function createLogger(config?: Partial<LoggerConfig>): Logger {
  return new Logger(config);
}

export function getLogger(): Logger {
  return Logger.getInstance();
}
