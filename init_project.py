#!/usr/bin/env python3
"""
Project initialization script for MLOps project
"""

import os
import subprocess
import sys

def run_command(command, description):
    """Run a shell command and handle errors"""
    print(f"Running: {description}")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✓ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ {description} failed: {e}")
        print(f"Error output: {e.stderr}")
        return False

def init_project():
    """Initialize the MLOps project"""
    print("🚀 Initializing MLOps Project...")
    
    # Create necessary directories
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
        print(f"✓ Created directory: {directory}")
    
    # Initialize Git repository
    if not os.path.exists(".git"):
        if run_command("git init", "Initialize Git repository"):
            run_command("git add .", "Add all files to Git")
            run_command('git commit -m "Initial commit: MLOps project structure"', "Make initial commit")
    
    # Create virtual environment
    if not os.path.exists("venv"):
        if run_command("python -m venv venv", "Create virtual environment"):
            print("✓ Virtual environment created")
            print("  To activate: source venv/bin/activate (Unix/macOS)")
            print("  To activate: venv\\Scripts\\activate (Windows)")
    
    # Install dependencies
    print("\n📦 Installing dependencies...")
    if os.path.exists("venv"):
        if sys.platform == "win32":
            pip_cmd = "venv\\Scripts\\pip install -r requirements.txt"
        else:
            pip_cmd = "venv/bin/pip install -r requirements.txt"
        
        run_command(pip_cmd, "Install Python dependencies")
    
    # Create .env file
    if not os.path.exists(".env"):
        run_command("python setup_env.py", "Create environment file")
    
    print("\n🎉 Project initialization completed!")
    print("\nNext steps:")
    print("1. Activate virtual environment")
    print("2. Train a model: python src/models/train_model.py")
    print("3. Run the API: uvicorn app.main:app --reload")
    print("4. Visit: http://localhost:8000/docs for API documentation")

if __name__ == "__main__":
    init_project() 