"""FastAPI web service for Prescription Violation Prediction.

This module provides REST API endpoints for:
- Single prescription prediction
- Batch prescription prediction
- Model information
- Health check

Usage:
    uvicorn src.api.fastapi_server:app --reload --host 0.0.0.0 --port 8000
"""

import sys
from pathlib import Path
from typing import List

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware

from src.predict import PrescriptionPredictor, PredictionResult
from src.api.models import (
    PrescriptionRequest,
    PrescriptionBatchRequest,
    PredictionResponse,
    BatchPredictionResponse,
    ModelInfoResponse,
    HealthResponse,
    ErrorResponse,
    ViolationInfo,
    ComplianceReportResponse,
    ModificationInfo,
)


# Initialize FastAPI app
app = FastAPI(
    title="药师处方违规概率贝叶斯反推与合规建议系统",
    description="""
    提供处方违规概率预测、规则检查和合规建议的 REST API 接口。

    ## 功能

    - **单处方预测** - 给定处方数据，预测违规概率
    - **批量预测** - 批量处理多条处方
    - **规则检查** - 仅基于规则引擎检查违规
    - **模型信息** - 查看模型状态和统计信息

    ## 基础 URL

    - 本地开发: http://localhost:8000
    - API 文档: http://localhost:8000/docs
    """,
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global predictor instance
_predictor: PrescriptionPredictor = None


def get_predictor() -> PrescriptionPredictor:
    """Get or create the predictor instance."""
    global _predictor
    if _predictor is None:
        _predictor = PrescriptionPredictor(
            model_path="model/prescription_model.pkl",
            config_dir="config",
            data_dir="data",
        )
        _predictor.load_components()
    return _predictor


def prescription_to_dict(req: PrescriptionRequest) -> dict:
    """Convert PrescriptionRequest to dictionary format expected by predictor."""
    return {
        "prescription_id": req.prescription_id,
        "patient_id": req.patient_id,
        "patient_age": req.patient_age,
        "patient_gender": req.patient_gender,
        "patient_type": req.patient_type,
        "diagnosis_codes": req.diagnosis_codes,
        "diagnosis_names": req.diagnosis_names,
        "prescription_date": req.prescription_date,
        "doctor_id": req.doctor_id,
        "department": req.department,
        "drugs": [d.model_dump() for d in req.drugs],
    }


def result_to_response(result: PredictionResult) -> PredictionResponse:
    """Convert PredictionResult to PredictionResponse."""
    violations = [
        ViolationInfo(
            rule_id=v.rule_id,
            severity=v.severity,
            description=v.description,
            suggestion=v.suggestion,
        )
        for v in result.rule_violations
    ]

    compliance_report = None
    if result.compliance_report:
        modifications = [
            ModificationInfo(
                action=m.get("action", ""),
                description=m.get("description", ""),
                probability_improvement=m.get("probability_improvement", 0.0),
                clinical_impact=m.get("clinical_impact", "低"),
            )
            for m in result.compliance_report.modifications
        ] if result.compliance_report.modifications else []

        compliance_report = ComplianceReportResponse(
            summary=result.compliance_report.summary,
            modifications=modifications,
        )

    return PredictionResponse(
        prescription_id=result.prescription_id,
        violation_probability=result.violation_probability,
        normal_probability=result.normal_probability,
        is_high_risk=result.is_high_risk,
        has_violations=result.has_violations,
        rule_violations=violations,
        compliance_report=compliance_report,
        prediction_timestamp=result.prediction_timestamp,
    )


@app.get("/", tags=["root"])
async def root():
    """Root endpoint - redirect to docs."""
    return {
        "message": "药师处方违规概率贝叶斯反推与合规建议系统 API",
        "docs": "/docs",
        "version": "1.0.0",
    }


@app.get("/health", response_model=HealthResponse, tags=["health"])
async def health_check():
    """Health check endpoint."""
    predictor = get_predictor()
    model_info = predictor.get_model_info()

    return HealthResponse(
        status="healthy",
        version="1.0.0",
        model_loaded=model_info.get("model_loaded", False),
    )


@app.get("/model-info", response_model=ModelInfoResponse, tags=["model"])
async def get_model_info():
    """Get model information and status."""
    predictor = get_predictor()
    info = predictor.get_model_info()

    return ModelInfoResponse(
        model_loaded=info.get("model_loaded", False),
        components_ready=info.get("components_ready", {}),
        model=info.get("model"),
        rule_summary=info.get("rule_summary"),
    )


@app.post("/predict", response_model=PredictionResponse, tags=["prediction"])
async def predict_prescription(request: PrescriptionRequest):
    """
    预测单条处方的违规概率。

    接收处方数据，返回：
    - 违规概率
    - 规则违规列表
    - 合规建议
    """
    try:
        predictor = get_predictor()
        prescription_data = prescription_to_dict(request)
        result = predictor.predict_from_dict(prescription_data)
        return result_to_response(result)
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"预测失败: {str(e)}",
        )


@app.post("/batch-predict", response_model=BatchPredictionResponse, tags=["prediction"])
async def batch_predict_prescriptions(request: PrescriptionBatchRequest):
    """
    批量预测多条处方的违规概率。

    接收处方列表，返回批量预测结果。
    """
    try:
        predictor = get_predictor()

        # Convert all prescriptions
        prescriptions_data = [prescription_to_dict(req) for req in request.prescriptions]

        # Parse prescriptions
        from src.data.prescription_parser import PrescriptionParser
        parser = PrescriptionParser()
        prescriptions = []
        for data in prescriptions_data:
            try:
                p = parser.parse_from_dict(data)
                prescriptions.append(p)
            except Exception as e:
                # Skip invalid prescriptions
                continue

        if not prescriptions:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="没有有效的处方数据",
            )

        # Batch predict
        batch_result = predictor.batch_predict(
            prescriptions,
            high_risk_only=request.high_risk_only
        )

        # Convert results
        results = [result_to_response(r) for r in batch_result.results]

        return BatchPredictionResponse(
            total_count=batch_result.total_count,
            high_risk_count=batch_result.high_risk_count,
            violation_count=batch_result.violation_count,
            high_risk_rate=batch_result.high_risk_count / batch_result.total_count if batch_result.total_count > 0 else 0,
            violation_rate=batch_result.violation_count / batch_result.total_count if batch_result.total_count > 0 else 0,
            summary=batch_result.summary,
            results=results,
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"批量预测失败: {str(e)}",
        )


@app.post("/rules-check", response_model=PredictionResponse, tags=["rules"])
async def rules_check_prescription(request: PrescriptionRequest):
    """
    仅基于规则引擎检查处方违规（不调用贝叶斯模型）。

    适用于快速规则检查场景。
    """
    try:
        predictor = get_predictor()
        prescription_data = prescription_to_dict(request)

        from src.data.prescription_parser import PrescriptionParser
        parser = PrescriptionParser()
        prescription = parser.parse_from_dict(prescription_data)

        # Check rules only
        violation_set = predictor.check_rules(prescription)

        # Build result manually
        from datetime import datetime
        result = PredictionResult(
            prescription_id=request.prescription_id,
            violation_probability=0.5,  # Not computed for rules-only check
            normal_probability=0.5,
            rule_violations=list(violation_set.violations),
            has_violations=violation_set.has_violations(),
            is_high_risk=violation_set.has_critical(),
            prediction_timestamp=datetime.now().isoformat(),
        )

        return result_to_response(result)
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"规则检查失败: {str(e)}",
        )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)