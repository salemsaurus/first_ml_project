"""
FastAPI application for MLOps project
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import os
from typing import Dict, Any

# Initialize FastAPI app
app = FastAPI(
    title="MLOps Project API",
    description="A production-ready API for machine learning models",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pydantic models for request/response
class PredictionRequest(BaseModel):
    features: Dict[str, Any]

class PredictionResponse(BaseModel):
    prediction: float
    confidence: float
    model_version: str

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    version: str

# Global variable for model
model = None
model_version = "1.0.0"

@app.on_event("startup")
async def load_model():
    """Load the trained model on startup"""
    global model
    model_path = os.getenv("MODEL_PATH", "models/model.joblib")
    
    try:
        if os.path.exists(model_path):
            model = joblib.load(model_path)
        else:
            print(f"Warning: Model file not found at {model_path}")
    except Exception as e:
        print(f"Error loading model: {e}")

@app.get("/", response_model=Dict[str, str])
async def root():
    """Root endpoint"""
    return {
        "message": "Welcome to MLOps Project API",
        "version": "1.0.0",
        "docs": "/docs"
    }

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    return HealthResponse(
        status="healthy",
        model_loaded=model is not None,
        version=model_version
    )

@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    """Make predictions using the loaded model"""
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Please check the model file."
        )
    
    try:
        # Convert features to the format expected by your model
        # This is a placeholder - adjust based on your actual model
        features = list(request.features.values())
        
        # Make prediction
        prediction = model.predict([features])[0]
        
        # For demonstration, using a simple confidence score
        confidence = 0.95
        
        return PredictionResponse(
            prediction=float(prediction),
            confidence=confidence,
            model_version=model_version
        )
    
    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=f"Prediction failed: {str(e)}"
        )

@app.get("/model-info")
async def model_info():
    """Get information about the loaded model"""
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded"
        )
    
    return {
        "model_type": type(model).__name__,
        "version": model_version,
        "features": getattr(model, 'feature_names_in_', 'Unknown'),
        "parameters": getattr(model, 'get_params', lambda: {})()
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000) 