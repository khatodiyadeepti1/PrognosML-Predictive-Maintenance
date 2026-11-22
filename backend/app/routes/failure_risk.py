from fastapi import APIRouter, HTTPException

from app.services.prediction_service import predict_failure_risk

router = APIRouter(
    prefix="/api/failure-risk",
    tags=["Failure Risk Assessment"]
)


# Get available datasets
@router.get("/datasets")
def get_datasets():

    return {
        "datasets": ["FD001", "FD002", "FD003", "FD004"]
    }


# Predict failure risk for an engine
@router.get("/{dataset}/predict/{engine_id}")
def predict_engine_risk(dataset: str, engine_id: int):

    try:
        result = predict_failure_risk(
            dataset.upper(),
            engine_id
        )

        return result

    except Exception as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )