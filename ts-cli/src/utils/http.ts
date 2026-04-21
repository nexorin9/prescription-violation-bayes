/**
 * HTTP 工具模块
 * 提供统一的 HTTP 请求配置和错误处理
 */
import axios, { AxiosInstance, AxiosRequestConfig, AxiosError } from 'axios';

export interface HttpClientConfig {
  baseURL: string;
  timeout?: number;
  headers?: Record<string, string>;
}

export interface ApiResponse<T = any> {
  success: boolean;
  data?: T;
  error?: string;
  message?: string;
}

/**
 * 创建配置好的 axios 实例
 */
export function createHttpClient(config: HttpClientConfig): AxiosInstance {
  return axios.create({
    baseURL: config.baseURL,
    timeout: config.timeout || 30000,
    headers: {
      'Content-Type': 'application/json',
      ...config.headers,
    },
  });
}

/**
 * 处理 API 错误
 */
export function handleApiError(error: unknown): string {
  if (axios.isAxiosError(error)) {
    const axiosError = error as AxiosError;
    if (axiosError.code === 'ECONNREFUSED') {
      return '无法连接到服务器，请确保服务正在运行';
    }
    if (axiosError.code === 'ETIMEDOUT') {
      return '请求超时，请稍后重试';
    }
    if (axiosError.response) {
      const status = axiosError.response.status;
      const data = axiosError.response.data as any;
      if (status === 400) {
        return `请求参数错误: ${data?.detail || '未知错误'}`;
      }
      if (status === 404) {
        return 'API 端点不存在';
      }
      if (status === 500) {
        return '服务器内部错误';
      }
      return `API 错误 (${status}): ${data?.detail || axiosError.message}`;
    }
    return axiosError.message;
  }
  return String(error);
}

/**
 * 检查响应是否成功
 */
export function isSuccessResponse(response: any): boolean {
  return response && response.status >= 200 && response.status < 300;
}

/**
 * 等待指定毫秒数
 */
export function delay(ms: number): Promise<void> {
  return new Promise(resolve => setTimeout(resolve, ms));
}

/**
 * 带重试的请求
 */
export async function requestWithRetry<T>(
  requestFn: () => Promise<T>,
  maxRetries: number = 3,
  retryDelay: number = 1000
): Promise<T> {
  let lastError: unknown;
  for (let i = 0; i < maxRetries; i++) {
    try {
      return await requestFn();
    } catch (error) {
      lastError = error;
      if (i < maxRetries - 1) {
        await delay(retryDelay * (i + 1));
      }
    }
  }
  throw lastError;
}
