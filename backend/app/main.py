from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.routes.rul import router as rul_router
from app.routes.failure_risk import router as failure_risk_router
from app.routes.advanced import router as advanced_router
# Initialize FastAPI application
app = FastAPI(
    title="PrognosML API",
    description="Machine Learning Based Predictive Maintenance and Fault Diagnosis System",
    version="1.0.0"
)

# Allow communication with React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
# Register RUL Prediction API
app.include_router(rul_router)
app.include_router(failure_risk_router)
app.include_router(advanced_router)

# Homepage API
@app.get("/")
def home():
    return {
        "project": "PrognosML",
        "message": "Welcome to PrognosML API",
        "status": "Backend running successfully"
    }


# Backend health check
@app.get("/api/health")
def health_check():
    return {
        "project": "PrognosML",
        "status": "Healthy",
        "modules": [
            "RUL Prediction",
            "Failure Risk Assessment",
            "Degradation Forecasting",
            "Anomaly Detection",
            "Fault Diagnosis"
        ]
    }


# API information
@app.get("/api")
def api_info():
    return {
        "name": "PrognosML",
        "version": "1.0.0",
        "description": "Predictive Maintenance and Fault Diagnosis API"
    }

# Run API documentation in browser
@app.get("/api/info")
def api_info():
    return {
        "project": "PrognosML",
        "documentation": "/docs",
        "status": "Running"
    }