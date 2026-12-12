import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
import logging
import json
from datetime import datetime

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ReadmissionPredictor:
    """
    Builds and evaluates models to predict patient readmission risk.
    Uses multiple algorithms for ensemble comparison.
    """
    
    def __init__(self):
        """Initialize predictor with model instances."""
        self.models = {
            'logistic_regression': LogisticRegression(max_iter=1000, random_state=42),
            'random_forest': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        }
        self.results = {}
        self.feature_importance = {}
        self.scalers = {}
        
    def prepare_features(self, df: pd.DataFrame) -> tuple:
        """
        Prepare features for modeling.
        
        Args:
            df: Patient data from generator
            
        Returns:
            X (features), y (target), feature names
        """
        logger.info("Preparing features for modeling...")
        
        try:
            df_model = df.copy()
            
            # Target variable
            y = df_model['readmitted_30_days']
            
            # Select features
            numeric_features = [
                'age', 'length_of_stay', 'hospital_charges',
                'num_comorbidities', 'num_medications',
                'previous_hospitalizations', 'systolic_bp_admission',
                'heart_rate_admission', 'hemoglobin_g_dl', 'creatinine_mg_dl'
            ]
            
            # Encode categorical features
            categorical_features = ['gender', 'primary_diagnosis', 'department', 'insurance_type']
            
            # Create copies for encoding
            df_encoded = df_model.copy()
            
            label_encoders = {}
            for col in categorical_features:
                le = LabelEncoder()
                df_encoded[col] = le.fit_transform(df_encoded[col])
                label_encoders[col] = le
            
            # Combine features
            X = df_encoded[numeric_features + categorical_features]
            
            # Handle missing values
            X = X.fillna(X.mean(numeric_only=True))
            
            logger.info(f"Features prepared. Shape: {X.shape}")
            logger.info(f"Feature columns: {list(X.columns)}")
            logger.info(f"Target distribution: {y.value_counts().to_dict()}")
            
            return X, y, list(X.columns), label_encoders
            
        except Exception as e:
            logger.error(f"Error preparing features: {str(e)}")
            raise
    
    def train_models(self, X: pd.DataFrame, y: pd.Series) -> dict:
        """
        Train multiple models and evaluate performance.
        
        Args:
            X: Feature matrix
            y: Target vector
            
        Returns:
            Dictionary of model results
        """
        logger.info("Splitting data into train/test sets (80/20)...")
        
        try:
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )
            
            logger.info(f"Train set: {X_train.shape}, Test set: {X_test.shape}")
            logger.info(f"Train readmission rate: {y_train.mean():.2%}")
            logger.info(f"Test readmission rate: {y_test.mean():.2%}")
            
            # Train and evaluate each model
            for model_name, model in self.models.items():
                logger.info(f"\nTraining {model_name}...")
                
                # Scale features for Logistic Regression
                if model_name == 'logistic_regression':
                    scaler = StandardScaler()
                    X_train_scaled = scaler.fit_transform(X_train)
                    X_test_scaled = scaler.transform(X_test)
                    self.scalers[model_name] = scaler
                    
                    model.fit(X_train_scaled, y_train)
                    y_pred = model.predict(X_test_scaled)
                    y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
                else:
                    model.fit(X_train, y_train)
                    y_pred = model.predict(X_test)
                    y_pred_proba = model.predict_proba(X_test)[:, 1]
                
                # Evaluate
                accuracy = accuracy_score(y_test, y_pred)
                precision = precision_score(y_test, y_pred, zero_division=0)
                recall = recall_score(y_test, y_pred, zero_division=0)
                f1 = f1_score(y_test, y_pred, zero_division=0)
                roc_auc = roc_auc_score(y_test, y_pred_proba)
                
                self.results[model_name] = {
                    'accuracy': accuracy,
                    'precision': precision,
                    'recall': recall,
                    'f1': f1,
                    'roc_auc': roc_auc,
                    'confusion_matrix': confusion_matrix(y_test, y_pred).tolist(),
                    'classification_report': classification_report(y_test, y_pred, output_dict=True, zero_division=0)
                }
                
                logger.info(f"  Accuracy:  {accuracy:.4f}")
                logger.info(f"  Precision: {precision:.4f}")
                logger.info(f"  Recall:    {recall:.4f}")
                logger.info(f"  F1 Score:  {f1:.4f}")
                logger.info(f"  ROC-AUC:   {roc_auc:.4f}")
                
                # Feature importance (for tree-based models)
                if hasattr(model, 'feature_importances_'):
                    importances = model.feature_importances_
                    self.feature_importance[model_name] = {
                        col: float(imp) for col, imp in zip(X.columns, importances)
                    }
            
            return self.results
            
        except Exception as e:
            logger.error(f"Error training models: {str(e)}")
            raise
    
    def get_risk_predictions(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Get risk predictions for all patients using ensemble voting.
        
        Args:
            X: Feature matrix
            
        Returns:
            DataFrame with predictions and risk scores
        """
        logger.info("Generating ensemble predictions...")
        
        predictions = []
        
        for model_name, model in self.models.items():
            if model_name == 'logistic_regression' and model_name in self.scalers:
                X_scaled = self.scalers[model_name].transform(X)
                proba = model.predict_proba(X_scaled)[:, 1]
            else:
                proba = model.predict_proba(X)[:, 1]
            
            predictions.append(proba)
        
        # Ensemble average
        ensemble_risk = np.mean(predictions, axis=0)
        
        result_df = pd.DataFrame({
            'patient_id': range(1001, 1001 + len(X)),
            'readmission_risk_pct': (ensemble_risk * 100).round(2),
            'risk_level': pd.cut(ensemble_risk, 
                                bins=[0, 0.15, 0.30, 0.50, 1.0],
                                labels=['Low', 'Moderate', 'High', 'Very High'])
        })
        
        logger.info(f"\nRisk Distribution:")
        logger.info(result_df['risk_level'].value_counts())
        
        return result_df
    
    def get_top_risk_patients(self, predictions: pd.DataFrame, n: int = 20) -> pd.DataFrame:
        """Get top N patients at risk for readmission."""
        return predictions.nlargest(n, 'readmission_risk_pct')
    
    def save_results(self, output_path: str = 'readmission_results.json') -> None:
        """Save model results to JSON file."""
        output = {
            'timestamp': datetime.now().isoformat(),
            'model_performance': self.results,
            'feature_importance': self.feature_importance
        }
        
        with open(output_path, 'w') as f:
            json.dump(output, f, indent=2)
        
        logger.info(f"Results saved to {output_path}")


if __name__ == "__main__":
    # Import data generator
    from data_generator import PatientDataGenerator
    
    # Generate patient data
    logger.info("=" * 70)
    logger.info("READMISSION PREDICTION MODEL")
    logger.info("=" * 70)
    
    generator = PatientDataGenerator(n_patients=2000)
    patient_df = generator.generate_patients()
    
    # Train predictor
    predictor = ReadmissionPredictor()
    X, y, feature_names, encoders = predictor.prepare_features(patient_df)
    results = predictor.train_models(X, y)
    
    # Get predictions
    predictions = predictor.get_risk_predictions(X)
    top_risk = predictor.get_top_risk_patients(predictions, n=20)
    
    # Display results
    print("\n" + "=" * 70)
    print("MODEL PERFORMANCE SUMMARY")
    print("=" * 70)
    
    for model_name, metrics in results.items():
        print(f"\n{model_name.upper()}")
        print(f"  ROC-AUC:   {metrics['roc_auc']:.4f}")
        print(f"  Accuracy:  {metrics['accuracy']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall:    {metrics['recall']:.4f}")
    
    print("\n" + "=" * 70)
    print("TOP 20 HIGH-RISK PATIENTS FOR READMISSION")
    print("=" * 70)
    print(top_risk.to_string(index=False))
    
    print("\n" + "=" * 70)
    print("RISK DISTRIBUTION")
    print("=" * 70)
    print(predictions['risk_level'].value_counts().sort_index())
    
    # Save results
    predictor.save_results()
