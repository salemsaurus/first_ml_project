"""
Model training script for the MLOps project
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import joblib
import os
from datetime import datetime
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ModelTrainer:
    """Class for training and managing machine learning models"""
    
    def __init__(self, model_path: str = "models/"):
        self.model_path = model_path
        self.model = None
        self.model_info = {}
        
    def generate_sample_data(self, n_samples: int = 1000) -> pd.DataFrame:
        """Generate sample data for demonstration"""
        np.random.seed(42)
        
        # Generate synthetic features
        feature1 = np.random.normal(0, 1, n_samples)
        feature2 = np.random.normal(0, 1, n_samples)
        feature3 = np.random.normal(0, 1, n_samples)
        
        # Generate target with some noise
        target = 2 * feature1 + 1.5 * feature2 - 0.5 * feature3 + np.random.normal(0, 0.1, n_samples)
        
        return pd.DataFrame({
            'feature1': feature1,
            'feature2': feature2,
            'feature3': feature3,
            'target': target
        })
    
    def prepare_data(self, data: pd.DataFrame) -> tuple:
        """Prepare data for training"""
        X = data.drop('target', axis=1)
        y = data['target']
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        return X_train, X_test, y_train, y_test
    
    def train_model(self, X_train: pd.DataFrame, y_train: pd.Series) -> RandomForestRegressor:
        """Train the model"""
        logger.info("Training Random Forest model...")
        
        model = RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            random_state=42
        )
        
        model.fit(X_train, y_train)
        return model
    
    def evaluate_model(self, model: RandomForestRegressor, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
        """Evaluate the model performance"""
        y_pred = model.predict(X_test)
        
        mse = mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        metrics = {
            'mse': mse,
            'rmse': np.sqrt(mse),
            'r2_score': r2
        }
        
        logger.info(f"Model Performance - MSE: {mse:.4f}, R²: {r2:.4f}")
        return metrics
    
    def save_model(self, model: RandomForestRegressor, metrics: dict):
        """Save the trained model and metadata"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Save model
        model_filename = f"model_{timestamp}.joblib"
        model_path = os.path.join(self.model_path, model_filename)
        joblib.dump(model, model_path)
        
        # Save metadata
        metadata = {
            'model_path': model_path,
            'timestamp': timestamp,
            'model_type': 'RandomForestRegressor',
            'features': list(model.feature_names_in_),
            'metrics': metrics,
            'version': '1.0.0'
        }
        
        metadata_filename = f"metadata_{timestamp}.json"
        metadata_path = os.path.join(self.model_path, metadata_filename)
        
        import json
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        # Create a symlink to the latest model
        latest_model_path = os.path.join(self.model_path, "model.joblib")
        if os.path.exists(latest_model_path):
            os.remove(latest_model_path)
        os.symlink(model_filename, latest_model_path)
        
        logger.info(f"Model saved to {model_path}")
        logger.info(f"Metadata saved to {metadata_path}")
        
        return model_path, metadata_path
    
    def run_training_pipeline(self):
        """Run the complete training pipeline"""
        logger.info("Starting model training pipeline...")
        
        # Generate sample data
        data = self.generate_sample_data()
        logger.info(f"Generated {len(data)} samples")
        
        # Prepare data
        X_train, X_test, y_train, y_test = self.prepare_data(data)
        logger.info(f"Training set: {X_train.shape}, Test set: {X_test.shape}")
        
        # Train model
        model = self.train_model(X_train, y_train)
        
        # Evaluate model
        metrics = self.evaluate_model(model, X_test, y_test)
        
        # Save model
        model_path, metadata_path = self.save_model(model, metrics)
        
        logger.info("Training pipeline completed successfully!")
        
        return model, metrics

def main():
    """Main function to run the training pipeline"""
    trainer = ModelTrainer()
    model, metrics = trainer.run_training_pipeline()
    
    print("\nTraining completed!")
    print(f"Model performance: {metrics}")

if __name__ == "__main__":
    main() 