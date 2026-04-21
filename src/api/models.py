"""Pydantic models for FastAPI request/response schemas."""

from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field


class DrugItem(BaseModel):
    """Drug item in a prescription."""
    drug_code: str = Field(..., description="药品编码")
    drug_name: str = Field(..., description="药品名称")
    dosage: float = Field(..., description="剂量")
    unit: str = Field(..., description="剂量单位")
    route: str = Field(..., description="给药途径")
    frequency: str = Field(..., description="用药频率")


class PrescriptionRequest(BaseModel):
    """Request model for single prescription prediction."""
    prescription_id: str = Field(..., description="处方编号")
    patient_id: str = Field(..., description="患者ID")
    patient_age: int = Field(..., description="患者年龄")
    patient_gender: str = Field(..., description="患者性别")
    patient_type: str = Field(..., description="患者类型 (outpatient/inpatient)")
    diagnosis_codes: List[str] = Field(..., description="诊断编码列表")
    diagnosis_names: List[str] = Field(..., description="诊断名称列表")
    prescription_date: str = Field(..., description="处方日期")
    doctor_id: str = Field(..., description="医生ID")
    department: str = Field(..., description="科室")
    drugs: List[DrugItem] = Field(..., description="药品列表")


class PrescriptionBatchRequest(BaseModel):
    """Request model for batch prescription prediction."""
    prescriptions: List[PrescriptionRequest] = Field(..., description="处方列表")
    high_risk_only: bool = Field(default=False, description="仅返回高风险结果")


class ViolationInfo(BaseModel):
    """Violation information."""
    rule_id: str = Field(..., description="规则ID")
    severity: str = Field(..., description="严重程度 (critical/high/medium/low)")
    description: str = Field(..., description="违规描述")
    suggestion: Optional[str] = Field(None, description="整改建议")


class ModificationInfo(BaseModel):
    """Modification recommendation."""
    action: str = Field(..., description="改动动作")
    description: str = Field(..., description="改动描述")
    probability_improvement: float = Field(..., description="概率提升")
    clinical_impact: str = Field(..., description="临床影响")


class ComplianceReportResponse(BaseModel):
    """Compliance report in response."""
    summary: str = Field(..., description="汇总")
    modifications: List[ModificationInfo] = Field(default_factory=list, description="建议改动")


class PredictionResponse(BaseModel):
    """Response model for single prescription prediction."""
    prescription_id: str = Field(..., description="处方编号")
    violation_probability: float = Field(..., description="违规概率")
    normal_probability: float = Field(..., description="正常概率")
    is_high_risk: bool = Field(..., description="是否高风险")
    has_violations: bool = Field(..., description="是否有规则违规")
    rule_violations: List[ViolationInfo] = Field(default_factory=list, description="规则违规列表")
    compliance_report: Optional[ComplianceReportResponse] = Field(None, description="合规建议报告")
    prediction_timestamp: str = Field(..., description="预测时间戳")


class BatchPredictionResponse(BaseModel):
    """Response model for batch prediction."""
    total_count: int = Field(..., description="处理总数")
    high_risk_count: int = Field(..., description="高风险数")
    violation_count: int = Field(..., description="规则违规数")
    high_risk_rate: float = Field(..., description="高风险比例")
    violation_rate: float = Field(..., description="违规比例")
    summary: Dict[str, Any] = Field(default_factory=dict, description="汇总统计")
    results: List[PredictionResponse] = Field(..., description="预测结果列表")


class ModelInfoResponse(BaseModel):
    """Response model for model information."""
    model_loaded: bool = Field(..., description="模型是否已加载")
    components_ready: Dict[str, bool] = Field(..., description="组件就绪状态")
    model: Optional[Dict[str, Any]] = Field(None, description="模型信息")
    rule_summary: Optional[Dict[str, Any]] = Field(None, description="规则摘要")


class HealthResponse(BaseModel):
    """Response model for health check."""
    status: str = Field(..., description="服务状态")
    version: str = Field(..., description="API版本")
    model_loaded: bool = Field(..., description="模型加载状态")


class ErrorResponse(BaseModel):
    """Response model for errors."""
    error: str = Field(..., description="错误信息")
    detail: Optional[str] = Field(None, description="详细错误信息")