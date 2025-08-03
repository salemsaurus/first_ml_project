"""
Tests for the model training and prediction functionality
"""

import pytest
import pandas as pd
import numpy as np
from src.models.train_model import ModelTrainer
from sklearn.ensemble import RandomForestRegressor

class TestModelTrainer:
    """Test cases for ModelTrainer class"""
    
    def setup_method(self):
        """Set up test fixtures"""
        self.trainer = ModelTrainer()
    
    def test_generate_sample_data(self):
        """Test sample data generation"""
        data = self.trainer.generate_sample_data(n_samples=100)
        
        assert isinstance(data, pd.DataFrame)
        assert len(data) == 100
        assert 'feature1' in data.columns
        assert 'feature2' in data.columns
        assert 'feature3' in data.columns
        assert 'target' in data.columns
    
    def test_prepare_data(self):
        """Test data preparation"""
        data = self.trainer.generate_sample_data(n_samples=100)
        X_train, X_test, y_train, y_test = self.trainer.prepare_data(data)
        
        assert len(X_train) + len(X_test) == len(data)
        assert len(y_train) + len(y_test) == len(data)
        assert X_train.shape[1] == 3  # 3 features
        assert 'target' not in X_train.columns
    
    def test_train_model(self):
        """Test model training"""
        data = self.trainer.generate_sample_data(n_samples=100)
        X_train, _, y_train, _ = self.trainer.prepare_data(data)
        
        model = self.trainer.train_model(X_train, y_train)
        
        assert isinstance(model, RandomForestRegressor)
        assert hasattr(model, 'predict')
    
    def test_evaluate_model(self):
        """Test model evaluation"""
        data = self.trainer.generate_sample_data(n_samples=100)
        X_train, X_test, y_train, y_test = self.trainer.prepare_data(data)
        model = self.trainer.train_model(X_train, y_train)
        
        metrics = self.trainer.evaluate_model(model, X_test, y_test)
        
        assert 'mse' in metrics
        assert 'rmse' in metrics
        assert 'r2_score' in metrics
        assert metrics['mse'] >= 0
        assert metrics['r2_score'] <= 1

def test_model_trainer_initialization():
    """Test ModelTrainer initialization"""
    trainer = ModelTrainer(model_path="test_models/")
    assert trainer.model_path == "test_models/"
    assert trainer.model is None

if __name__ == "__main__":
    pytest.main([__file__]) 