#!/usr/bin/env python3
"""
Environment setup script for MLOps project
"""

import os

def create_env_file():
    """Create a .env file with default configuration"""
    env_content = """# Environment Variables for MLOps Project

# API Settings
API_TITLE=MLOps Project API
API_VERSION=1.0.0
API_DESCRIPTION=A production-ready API for machine learning models

# Server Settings
HOST=0.0.0.0
PORT=8000
RELOAD=true

# Model Settings
MODEL_PATH=models/model.joblib
MODEL_VERSION=1.0.0

# Data Settings
DATA_PATH=data/
RAW_DATA_PATH=data/raw/
PROCESSED_DATA_PATH=data/processed/

# Database Settings (if needed)
DATABASE_URL=your_database_url_here

# Logging
LOG_LEVEL=INFO
LOG_FILE=logs/app.log

# API Keys (if needed)
API_KEY=your_api_key_here
"""
    
    with open('.env', 'w') as f:
        f.write(env_content)
    
    print("Created .env file with default configuration")
    print("Please update the values according to your needs")

if __name__ == "__main__":
    create_env_file() 