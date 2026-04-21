/**
 * 处方预测 HTTP 客户端
 * 调用 Python FastAPI/Web 服务进行处方违规预测
 */

import { AxiosInstance } from 'axios';
import { createHttpClient, handleApiError, requestWithRetry } from '../utils/http';
import { Logger, getLogger } from '../utils/logger';

// 处方数据结构
export interface Prescription {
  patient_id?: string;
  patient_type?: string; // 职工医保/居民医保/新农合/自费
  age?: number;
  gender?: string;
  diagnosis?: string;
  icd10_code?: string;
  drugs: Drug[];
}

export interface Drug {
  drug_code: string;
  drug_name: string;
  dosage: string;
  unit?: string;
  route?: string; // 口服/静注/肌注/外用等
  frequency?: string;
  days?: number;
}

// 预测请求
export interface PredictRequest {
  prescription: Prescription;
  include_advice?: boolean;
  include_counterfactual?: boolean;
}

// 预测响应
export interface ViolationInfo {
  rule_id: string;
  severity: 'high' | 'medium' | 'low';
  description: string;
  suggestion?: string;
}

export interface ModificationPlan {
  field: string;
  original_value: string;
  new_value: string;
  impact: 'high' | 'medium' | 'low';
}

export interface PredictResponse {
  prescription_id?: string;
  violation_probability: number;
  probability_level: 'high' | 'medium' | 'low';
  violations: ViolationInfo[];
  compliance_advice?: string;
  minimal_modifications?: ModificationPlan[];
  model_version?: string;
  timestamp: string;
}

// 批量预测请求
export interface BatchPredictRequest {
  prescriptions: Prescription[];
  include_advice?: boolean;
}

// 批量预测响应
export interface BatchPredictResponse {
  total: number;
  success: number;
  failed: number;
  results: PredictResponse[];
  summary: {
    avg_violation_probability: number;
    high_risk_count: number;
    medium_risk_count: number;
    low_risk_count: number;
  };
  timestamp: string;
}

// 模型信息
export interface ModelInfo {
  version: string;
  name: string;
  description: string;
  features: string[];
  rules_version: string;
  last_training_date?: string;
  accuracy?: number;
  auc?: number;
}

// 健康检查响应
export interface HealthResponse {
  status: 'healthy' | 'unhealthy';
  version: string;
  timestamp: string;
}

export interface ClientConfig {
  baseURL: string;
  timeout?: number;
  maxRetries?: number;
  verbose?: boolean;
}

export class PrescriptionClient {
  private httpClient: AxiosInstance;
  private logger: Logger;
  private config: ClientConfig;

  constructor(config: ClientConfig) {
    this.config = config;
    this.httpClient = createHttpClient({
      baseURL: config.baseURL,
      timeout: config.timeout || 30000,
    });
    this.logger = getLogger();
    if (config.verbose) {
      this.logger.setLevel(0); // DEBUG
    }
  }

  /**
   * 单处方预测
   */
  async predict(
    prescription: Prescription,
    options?: {
      includeAdvice?: boolean;
      includeCounterfactual?: boolean;
    }
  ): Promise<PredictResponse> {
    const startTime = Date.now();
    this.logger.debug(`发送预测请求: ${JSON.stringify(prescription).substring(0, 100)}...`);

    try {
      const request: PredictRequest = {
        prescription,
        include_advice: options?.includeAdvice ?? true,
        include_counterfactual: options?.includeCounterfactual ?? false,
      };

      const response = await requestWithRetry(
        () => this.httpClient.post<PredictResponse>('/predict', request),
        this.config.maxRetries || 3,
        1000
      );

      const duration = Date.now() - startTime;
      this.logger.logApiCall('/predict', 'POST', response.status, duration);
      this.logger.logPrediction(
        response.data.prescription_id || 'unknown',
        response.data.violation_probability,
        true
      );

      return response.data;
    } catch (error) {
      const duration = Date.now() - startTime;
      this.logger.logApiCall('/predict', 'POST', 0, duration);
      this.logger.logError('predict', error);
      throw new Error(handleApiError(error));
    }
  }

  /**
   * 批量预测
   */
  async batch_predict(
    prescriptions: Prescription[],
    options?: {
      includeAdvice?: boolean;
    }
  ): Promise<BatchPredictResponse> {
    const startTime = Date.now();
    this.logger.debug(`发送批量预测请求: ${prescriptions.length} 条处方`);

    try {
      const request: BatchPredictRequest = {
        prescriptions,
        include_advice: options?.includeAdvice ?? true,
      };

      const response = await requestWithRetry(
        () => this.httpClient.post<BatchPredictResponse>('/batch-predict', request),
        this.config.maxRetries || 3,
        1000
      );

      const duration = Date.now() - startTime;
      this.logger.logApiCall('/batch-predict', 'POST', response.status, duration);
      this.logger.info(`批量预测完成: ${response.data.success}/${response.data.total} 成功`);

      return response.data;
    } catch (error) {
      const duration = Date.now() - startTime;
      this.logger.logApiCall('/batch-predict', 'POST', 0, duration);
      this.logger.logError('batch_predict', error);
      throw new Error(handleApiError(error));
    }
  }

  /**
   * 获取模型信息
   */
  async get_model_info(): Promise<ModelInfo> {
    const startTime = Date.now();
    this.logger.debug('获取模型信息');

    try {
      const response = await requestWithRetry(
        () => this.httpClient.get<ModelInfo>('/model-info'),
        this.config.maxRetries || 3,
        1000
      );

      const duration = Date.now() - startTime;
      this.logger.logApiCall('/model-info', 'GET', response.status, duration);

      return response.data;
    } catch (error) {
      const duration = Date.now() - startTime;
      this.logger.logApiCall('/model-info', 'GET', 0, duration);
      this.logger.logError('get_model_info', error);
      throw new Error(handleApiError(error));
    }
  }

  /**
   * 健康检查
   */
  async health_check(): Promise<HealthResponse> {
    const startTime = Date.now();
    this.logger.debug('健康检查');

    try {
      const response = await this.httpClient.get<HealthResponse>('/health');
      const duration = Date.now() - startTime;
      this.logger.logApiCall('/health', 'GET', response.status, duration);
      return response.data;
    } catch (error) {
      const duration = Date.now() - startTime;
      this.logger.logApiCall('/health', 'GET', 0, duration);
      throw new Error(handleApiError(error));
    }
  }

  /**
   * 测试连接
   */
  async testConnection(): Promise<boolean> {
    try {
      await this.health_check();
      return true;
    } catch {
      return false;
    }
  }
}

/**
 * 创建默认配置的客户端
 */
export function createPrescriptionClient(baseURL: string = 'http://localhost:8000'): PrescriptionClient {
  return new PrescriptionClient({
    baseURL,
    timeout: 30000,
    maxRetries: 3,
  });
}
