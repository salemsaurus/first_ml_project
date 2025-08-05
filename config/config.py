"""
Configuration management for the MLOps project
"""

import os
from typing import Optional
from pydantic import BaseSettings

class Settings(BaseSettings):
    """Application settings"""
    
    # API Settings
    api_title: str = "MLOps Project API"
    api_version: str = "1.0.0"
    api_description: str = "A production-ready API for machine learning models"
    
    # Server Settings
    host: str = "0.0.0.0"
    port: int = 8000
    reload: bool = True
    
    # Model Settings
    model_path: str = "models/model.joblib"
    model_version: str = "1.0.0"
    
    # Data Settings
    data_path: str = "data/"
    raw_data_path: str = "data/raw/"
    processed_data_path: str = "data/processed/"
    
    # Database Settings (if needed)
    database_url: Optional[str] = None
    
    # Logging
    log_level: str = "INFO"
    log_file: str = "logs/app.log"
    
    class Config:
        env_file = ".env"
        case_sensitive = False

# Create settings instance
settings = Settings()

# Ensure directories exist
def create_directories():
    """Create necessary directories if they don't exist"""
    directories = [
        "data/raw",
        "data/processed",
        "data/external",
        "models",
        "logs",
        "notebooks"
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)

# Initialize directories
create_directories() 