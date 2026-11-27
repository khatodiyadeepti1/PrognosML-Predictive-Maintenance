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


# ============================================================
# INTELLIGENT FAULT DIAGNOSIS API
# ============================================================

@router.get("/fault-diagnosis")
def fault_diagnosis(
    dataset: str = "cwru",
    filename: str = None,
    engine_id: int = None,
    channel: int = None
):

    try:

        result = predict_fault_diagnosis(
            dataset=dataset,
            filename=filename,
            engine_id=engine_id,
            channel=channel
        )

        return result

    except ValueError as e:

        raise HTTPException(
            status_code=400,
            detail=str(e)
        )

    except FileNotFoundError as e:

        raise HTTPException(
            status_code=404,
            detail=str(e)
        )

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )