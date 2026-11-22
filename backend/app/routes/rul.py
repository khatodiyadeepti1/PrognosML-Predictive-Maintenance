from fastapi import APIRouter, HTTPException

from app.services.prediction_service import (
    get_available_engines,
    predict_rul
)

router = APIRouter(
    prefix="/api/rul",
    tags=["RUL Prediction"]
)


# Get available C-MAPSS datasets
@router.get("/datasets")
def get_datasets():

    return {
        "datasets": ["FD001", "FD002", "FD003", "FD004"]
    }


# Get available engines
@router.get("/{dataset}/engines")
def get_engines(dataset: str):

    try:
        engines = get_available_engines(dataset.upper())

        return {
            "dataset": dataset.upper(),
            "total_engines": len(engines),
            "engines": engines
        }

    except Exception as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )


# Predict remaining useful life
@router.get("/{dataset}/predict/{engine_id}")
def predict_engine_rul(dataset: str, engine_id: int):

    try:
        result = predict_rul(
            dataset.upper(),
            engine_id
        )

        return result

    except Exception as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )