# MLOps Project Makefile
# Common commands for development and deployment

.PHONY: help install test train run clean format lint

# Default target
help:
	@echo "Available commands:"
	@echo "  install    - Install dependencies"
	@echo "  test       - Run tests"
	@echo "  train      - Train the model"
	@echo "  run        - Run the FastAPI server"
	@echo "  clean      - Clean up generated files"
	@echo "  format     - Format code with black and isort"
	@echo "  lint       - Lint code with flake8"

# Install dependencies
install:
	pip install -r requirements.txt

# Run tests
test:
	pytest tests/ -v

# Train the model
train:
	python src/models/train_model.py

# Run the FastAPI server
run:
	uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

# Run the FastAPI server in production
run-prod:
	uvicorn app.main:app --host 0.0.0.0 --port 8000

# Clean up generated files
clean:
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -delete
	find . -type f -name "*.log" -delete
	rm -rf .pytest_cache/
	rm -rf .coverage
	rm -rf htmlcov/

# Format code
format:
	black src/ app/ tests/
	isort src/ app/ tests/

# Lint code
lint:
	flake8 src/ app/ tests/

# Run all checks
check: format lint test

# Create virtual environment
venv:
	python -m venv venv
	@echo "Virtual environment created. Activate it with:"
	@echo "  source venv/bin/activate  # On Unix/macOS"
	@echo "  venv\\Scripts\\activate     # On Windows"

# Setup development environment
setup: venv
	@echo "Activating virtual environment and installing dependencies..."
	@echo "Please run: source venv/bin/activate && make install" 