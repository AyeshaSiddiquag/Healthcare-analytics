import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class PatientDataGenerator:
    """
    Generates realistic hospital patient data for readmission analysis.
    Creates synthetic but clinically meaningful patient records.
    """
    
    def __init__(self, n_patients: int = 2000, random_seed: int = 42):
        """
        Initialize data generator.
        
        Args:
            n_patients: Number of patient records to generate
            random_seed: Random seed for reproducibility
        """
        self.n_patients = n_patients
        np.random.seed(random_seed)
        
        # Medical conditions (ICD-10 simplified)
        self.conditions = [
            'Pneumonia', 'Heart Failure', 'COPD', 'Diabetes',
            'Hypertension', 'Acute MI', 'Sepsis', 'Stroke',
            'Kidney Disease', 'Cancer', 'Asthma', 'Arthritis'
        ]
        
        # Comorbidities
        self.comorbidities = [
            'Diabetes', 'Hypertension', 'Coronary Artery Disease',
            'Chronic Kidney Disease', 'COPD', 'Obesity', 'Depression',
            'Atrial Fibrillation'
        ]
        
        # Hospital departments
        self.departments = [
            'General Medicine', 'Cardiology', 'Pulmonology',
            'Nephrology', 'Oncology', 'Orthopedics', 'Neurology'
        ]
        
    def generate_patients(self) -> pd.DataFrame:
        """Generate synthetic patient records."""
        logger.info(f"Generating {self.n_patients} patient records...")
        
        try:
            patients = {
                'patient_id': range(1001, 1001 + self.n_patients),
                'age': np.random.normal(62, 16, self.n_patients).astype(int),
                'gender': np.random.choice(['M', 'F'], self.n_patients),
                'admission_date': [
                    datetime.now() - timedelta(days=np.random.randint(1, 365))
                    for _ in range(self.n_patients)
                ],
                'primary_diagnosis': np.random.choice(self.conditions, self.n_patients),
                'department': np.random.choice(self.departments, self.n_patients),
            }
            
            df = pd.DataFrame(patients)
            
            # Length of stay (influenced by age and diagnosis)
            df['length_of_stay'] = np.random.gamma(shape=3, scale=2, size=self.n_patients).astype(int) + 1
            df['length_of_stay'] = df['length_of_stay'].clip(1, 60)
            
            # Hospital charges (influenced by LOS and age)
            base_charge = 5000
            df['hospital_charges'] = (
                base_charge + 
                (df['length_of_stay'] * np.random.normal(1200, 200, self.n_patients)) +
                (df['age'] * np.random.normal(80, 30, self.n_patients))
            ).astype(int)
            df['hospital_charges'] = df['hospital_charges'].clip(2000, 150000)
            
            # Readmission (dependent on age, LOS, comorbidities)
            readmission_prob = (
                0.08 +  # Base rate
                (df['age'] > 70) * 0.08 +  # Age factor
                (df['length_of_stay'] > 7) * 0.05 +  # Long stay factor
                np.random.normal(0, 0.02, self.n_patients)  # Random noise
            )
            readmission_prob = np.clip(readmission_prob, 0, 1)
            df['readmitted_30_days'] = (np.random.random(self.n_patients) < readmission_prob).astype(int)
            
            # Number of comorbidities
            df['num_comorbidities'] = np.random.poisson(1.5, self.n_patients)
            df['num_comorbidities'] = df['num_comorbidities'].clip(0, 5)
            
            # Medication count (more meds for older patients)
            df['num_medications'] = (
                np.random.poisson(3, self.n_patients) + 
                (df['age'] // 20)
            ).clip(0, 15)
            
            # Previous hospitalizations
            df['previous_hospitalizations'] = np.random.poisson(1.2, self.n_patients)
            
            # Discharge disposition
            dispositions = ['Home', 'Skilled Nursing Facility', 'Home Health Care', 'Inpatient Rehab']
            df['discharge_disposition'] = np.random.choice(dispositions, self.n_patients)
            
            # Vital signs at admission
            df['systolic_bp_admission'] = np.random.normal(135, 20, self.n_patients).astype(int)
            df['heart_rate_admission'] = np.random.normal(78, 12, self.n_patients).astype(int)
            
            # Lab values (simplified)
            df['hemoglobin_g_dl'] = np.random.normal(12.5, 1.8, self.n_patients).round(1)
            df['creatinine_mg_dl'] = np.random.exponential(1.0, self.n_patients).round(1)
            
            # Insurance type
            insurance = ['Medicare', 'Medicaid', 'Private', 'Uninsured']
            df['insurance_type'] = np.random.choice(insurance, self.n_patients)
            
            # Discharge date (admission + LOS)
            df['discharge_date'] = df['admission_date'] + df['length_of_stay'].apply(lambda x: timedelta(days=x))
            
            # Data quality checks
            self._validate_data(df)
            logger.info(f"Successfully generated {len(df)} patient records")
            
            return df
            
        except Exception as e:
            logger.error(f"Error generating patient data: {str(e)}")
            raise
    
    def _validate_data(self, df: pd.DataFrame) -> None:
        """Validate generated data for quality."""
        # Check for nulls
        nulls = df.isnull().sum().sum()
        if nulls > 0:
            logger.warning(f"Found {nulls} null values in generated data")
        
        # Check ranges
        if (df['age'] < 0).any() or (df['age'] > 120).any():
            logger.warning("Age values out of realistic range")
        
        if (df['length_of_stay'] < 1).any():
            logger.warning("Found LOS < 1 day")
        
        if (df['hospital_charges'] <= 0).any():
            logger.warning("Found non-positive hospital charges")
        
        logger.info(f"Data validation complete. Shape: {df.shape}")
    
    def get_summary_stats(self, df: pd.DataFrame) -> dict:
        """Return summary statistics."""
        return {
            'total_patients': len(df),
            'readmission_rate': df['readmitted_30_days'].mean() * 100,
            'avg_age': df['age'].mean(),
            'avg_length_of_stay': df['length_of_stay'].mean(),
            'avg_hospital_charges': df['hospital_charges'].mean(),
            'male_percentage': (df['gender'] == 'M').mean() * 100,
            'date_range': f"{df['admission_date'].min().date()} to {df['admission_date'].max().date()}"
        }


if __name__ == "__main__":
    # Test the generator
    generator = PatientDataGenerator(n_patients=2000)
    df = generator.generate_patients()
    
    print("\n" + "="*60)
    print("PATIENT DATA GENERATION SUMMARY")
    print("="*60)
    
    stats = generator.get_summary_stats(df)
    for key, value in stats.items():
        if isinstance(value, float):
            print(f"{key}: {value:.2f}")
        else:
            print(f"{key}: {value}")
    
    print("\nFirst 5 records:")
    print(df.head())
    
    print("\nData types:")
    print(df.dtypes)
    
    print("\n" + "="*60)
