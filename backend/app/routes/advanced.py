from fastapi import APIRouter, HTTPException

from app.services.prediction_service import (
    predict_degradation,
    predict_anomalies,
    predict_fault_diagnosis
)

router = APIRouter(
    prefix="/api",
    tags=["Advanced Predictive Maintenance"]
)


# ==================================================
# DEGRADATION FORECASTING
# ==================================================

@router.get("/degradation/{dataset}")
def degradation(dataset: str):

    try:
        return predict_degradation(dataset.lower())

    except Exception as error:
        raise HTTPException(status_code=400, detail=str(error))


# ==================================================
# ANOMALY DETECTION
# ==================================================

@router.get("/anomaly/{dataset}")
def anomaly(dataset: str):

    try:
        return predict_anomalies(dataset.lower())

    except Exception as error:
        raise HTTPException(status_code=400, detail=str(error))


# ==================================================
# FAULT DIAGNOSIS
# ==================================================

@router.get("/fault-diagnosis")
def fault_diagnosis(filename: str):

    try:
        return predict_fault_diagnosis(filename)

    except Exception as error:
        raise HTTPException(status_code=400, detail=str(error))