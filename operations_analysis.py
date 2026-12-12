import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging
import json

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class HospitalOperationsAnalyzer:
    """
    Analyzes hospital operations metrics including bed utilization,
    admission patterns, and staffing requirements.
    """
    
    def __init__(self):
        """Initialize operations analyzer."""
        self.bed_analysis = {}
        self.admission_analysis = {}
        self.los_analysis = {}
        self.staffing_recommendations = {}
        
    def analyze_bed_utilization(self, df: pd.DataFrame) -> dict:
        """
        Analyze bed occupancy patterns and utilization rates.
        
        Args:
            df: Patient data with admission and discharge dates
            
        Returns:
            Dictionary with bed utilization metrics
        """
        logger.info("Analyzing bed utilization...")
        
        try:
            # Calculate concurrent patients for each day
            date_range = pd.date_range(
                start=df['admission_date'].min(),
                end=df['discharge_date'].max(),
                freq='D'
            )
            
            concurrent_patients = []
            
            for date in date_range:
                # Patients admitted on or before this date AND discharged after this date
                active = df[
                    (df['admission_date'] <= date) & 
                    (df['discharge_date'] >= date)
                ]
                concurrent_patients.append(len(active))
            
            # Calculate statistics
            total_beds_needed = np.max(concurrent_patients)
            avg_occupancy = np.mean(concurrent_patients)
            occupancy_rate = (avg_occupancy / total_beds_needed * 100) if total_beds_needed > 0 else 0
            
            # Peak occupancy analysis
            peak_day_idx = np.argmax(concurrent_patients)
            peak_date = date_range[peak_day_idx]
            peak_patients = concurrent_patients[peak_day_idx]
            
            self.bed_analysis = {
                'total_beds_required': int(total_beds_needed),
                'average_occupancy': round(avg_occupancy, 2),
                'occupancy_rate_pct': round(occupancy_rate, 2),
                'peak_occupancy': int(peak_patients),
                'peak_date': peak_date.strftime('%Y-%m-%d'),
                'min_occupancy': int(np.min(concurrent_patients)),
                'std_dev_occupancy': round(np.std(concurrent_patients), 2)
            }
            
            logger.info(f"  Total beds required: {total_beds_needed}")
            logger.info(f"  Average occupancy: {avg_occupancy:.1f} patients")
            logger.info(f"  Occupancy rate: {occupancy_rate:.1f}%")
            logger.info(f"  Peak occupancy: {peak_patients} (on {peak_date.date()})")
            
            return self.bed_analysis
            
        except Exception as e:
            logger.error(f"Error analyzing bed utilization: {str(e)}")
            raise
    
    def analyze_admission_patterns(self, df: pd.DataFrame) -> dict:
        """
        Analyze admission patterns by day of week and time trends.
        
        Args:
            df: Patient data
            
        Returns:
            Dictionary with admission pattern metrics
        """
        logger.info("Analyzing admission patterns...")
        
        try:
            df_analysis = df.copy()
            df_analysis['admission_day'] = df_analysis['admission_date'].dt.day_name()
            df_analysis['admission_week'] = df_analysis['admission_date'].dt.isocalendar().week
            
            # Admissions by day of week
            admissions_by_day = df_analysis['admission_day'].value_counts()
            day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
            admissions_by_day = admissions_by_day.reindex([d for d in day_order if d in admissions_by_day.index])
            
            # Average admissions per day
            avg_admissions_per_day = len(df) / ((df['admission_date'].max() - df['admission_date'].min()).days + 1)
            
            # Busiest admission day
            busiest_day = admissions_by_day.idxmax() if len(admissions_by_day) > 0 else "N/A"
            busiest_count = int(admissions_by_day.max()) if len(admissions_by_day) > 0 else 0
            
            self.admission_analysis = {
                'total_admissions': len(df),
                'average_daily_admissions': round(avg_admissions_per_day, 1),
                'busiest_day': busiest_day,
                'admissions_on_busiest_day': busiest_count,
                'admissions_by_day': admissions_by_day.to_dict(),
                'admission_std_dev': round(admissions_by_day.std(), 2)
            }
            
            logger.info(f"  Total admissions: {len(df)}")
            logger.info(f"  Average daily admissions: {avg_admissions_per_day:.1f}")
            logger.info(f"  Busiest day: {busiest_day} ({busiest_count} admissions)")
            
            return self.admission_analysis
            
        except Exception as e:
            logger.error(f"Error analyzing admission patterns: {str(e)}")
            raise
    
    def analyze_length_of_stay(self, df: pd.DataFrame) -> dict:
        """
        Analyze length of stay (LOS) by diagnosis and patient demographics.
        
        Args:
            df: Patient data
            
        Returns:
            Dictionary with LOS metrics
        """
        logger.info("Analyzing length of stay patterns...")
        
        try:
            # Overall LOS statistics
            los_mean = df['length_of_stay'].mean()
            los_median = df['length_of_stay'].median()
            los_std = df['length_of_stay'].std()
            los_max = df['length_of_stay'].max()
            los_min = df['length_of_stay'].min()
            
            # LOS by diagnosis (top 5)
            los_by_diagnosis = df.groupby('primary_diagnosis')['length_of_stay'].agg(['mean', 'count']).round(2)
            los_by_diagnosis = los_by_diagnosis.sort_values('mean', ascending=False).head(5)
            
            # LOS by age group
            df['age_group'] = pd.cut(df['age'], bins=[0, 30, 50, 70, 120], 
                                     labels=['<30', '30-50', '50-70', '70+'])
            los_by_age = df.groupby('age_group')['length_of_stay'].agg(['mean', 'count']).round(2)
            
            # LOS by readmission
            los_readmitted = df[df['readmitted_30_days'] == 1]['length_of_stay'].mean()
            los_not_readmitted = df[df['readmitted_30_days'] == 0]['length_of_stay'].mean()
            
            self.los_analysis = {
                'average_los_days': round(los_mean, 2),
                'median_los_days': int(los_median),
                'std_dev_los': round(los_std, 2),
                'max_los_days': int(los_max),
                'min_los_days': int(los_min),
                'avg_los_readmitted_patients': round(los_readmitted, 2),
                'avg_los_non_readmitted_patients': round(los_not_readmitted, 2),
                'los_by_top_diagnoses': los_by_diagnosis[['mean', 'count']].to_dict(),
                'los_by_age_group': los_by_age[['mean', 'count']].to_dict()
            }
            
            logger.info(f"  Average LOS: {los_mean:.1f} days")
            logger.info(f"  Median LOS: {los_median:.0f} days")
            logger.info(f"  Readmitted patients avg LOS: {los_readmitted:.1f} days")
            logger.info(f"  Non-readmitted patients avg LOS: {los_not_readmitted:.1f} days")
            
            return self.los_analysis
            
        except Exception as e:
            logger.error(f"Error analyzing LOS: {str(e)}")
            raise
    
    def calculate_staffing_requirements(self, df: pd.DataFrame, beds: int) -> dict:
        """
        Calculate staffing requirements based on bed count and patient acuity.
        
        Args:
            df: Patient data
            beds: Number of hospital beds
            
        Returns:
            Staffing recommendations
        """
        logger.info("Calculating staffing requirements...")
        
        try:
            # Standard ratios (based on hospital best practices)
            nurse_patient_ratio = 1 / 4  # 1 nurse per 4 patients
            physician_patient_ratio = 1 / 10  # 1 physician per 10 patients
            support_staff_ratio = 1 / 3  # 1 support staff per 3 patients
            
            # Adjust for average occupancy
            avg_occupancy = df.shape[0] / ((df['discharge_date'].max() - df['admission_date'].min()).days + 1)
            
            # Calculate staffing needs
            nurses_needed = int(np.ceil(beds * nurse_patient_ratio * 1.3))  # 30% buffer for breaks/training
            physicians_needed = int(np.ceil(beds * physician_patient_ratio))
            support_staff_needed = int(np.ceil(beds * support_staff_ratio * 1.2))  # 20% buffer
            
            # Account for shifts (3 shifts per day)
            nurses_per_shift = int(np.ceil(nurses_needed / 3))
            physicians_per_shift = max(1, int(np.ceil(physicians_needed / 3)))
            support_per_shift = int(np.ceil(support_staff_needed / 3))
            
            # Calculate based on actual admission volume
            daily_admissions = len(df) / ((df['admission_date'].max() - df['admission_date'].min()).days + 1)
            
            self.staffing_recommendations = {
                'recommended_total_nurses': nurses_needed,
                'nurses_per_shift': nurses_per_shift,
                'recommended_total_physicians': physicians_needed,
                'physicians_per_shift': physicians_per_shift,
                'recommended_support_staff': support_staff_needed,
                'support_per_shift': support_per_shift,
                'basis': 'Standard hospital ratios with safety buffers',
                'staffing_efficiency_ratio': round(avg_occupancy / beds * 100, 1)
            }
            
            logger.info(f"  Recommended nurses: {nurses_needed} total ({nurses_per_shift} per shift)")
            logger.info(f"  Recommended physicians: {physicians_needed} total ({physicians_per_shift} per shift)")
            logger.info(f"  Recommended support staff: {support_staff_needed} total ({support_per_shift} per shift)")
            
            return self.staffing_recommendations
            
        except Exception as e:
            logger.error(f"Error calculating staffing: {str(e)}")
            raise
    
    def get_department_analysis(self, df: pd.DataFrame) -> dict:
        """
        Analyze metrics by department.
        
        Args:
            df: Patient data
            
        Returns:
            Department-level metrics
        """
        logger.info("Analyzing by department...")
        
        try:
            dept_stats = df.groupby('department').agg({
                'patient_id': 'count',
                'length_of_stay': ['mean', 'median'],
                'hospital_charges': 'mean',
                'readmitted_30_days': 'mean'
            }).round(2)
            
            dept_stats.columns = ['total_patients', 'avg_los', 'median_los', 'avg_charges', 'readmission_rate']
            dept_stats['readmission_rate'] = (dept_stats['readmission_rate'] * 100).round(1)
            
            logger.info("Department Summary:")
            logger.info(dept_stats)
            
            return dept_stats.to_dict()
            
        except Exception as e:
            logger.error(f"Error in department analysis: {str(e)}")
            raise
    
    def save_analysis(self, output_path: str = 'operations_analysis.json') -> None:
        """Save all analysis results to JSON file."""
        output = {
            'timestamp': datetime.now().isoformat(),
            'bed_analysis': self.bed_analysis,
            'admission_analysis': self.admission_analysis,
            'los_analysis': self.los_analysis,
            'staffing_recommendations': self.staffing_recommendations
        }
        
        with open(output_path, 'w') as f:
            json.dump(output, f, indent=2)
        
        logger.info(f"Analysis saved to {output_path}")


if __name__ == "__main__":
    from data_generator import PatientDataGenerator
    
    logger.info("=" * 70)
    logger.info("HOSPITAL OPERATIONS ANALYSIS")
    logger.info("=" * 70)
    
    # Generate data
    generator = PatientDataGenerator(n_patients=2000)
    df = generator.generate_patients()
    
    # Analyze operations
    analyzer = HospitalOperationsAnalyzer()
    bed_analysis = analyzer.analyze_bed_utilization(df)
    admission_analysis = analyzer.analyze_admission_patterns(df)
    los_analysis = analyzer.analyze_length_of_stay(df)
    staffing = analyzer.calculate_staffing_requirements(df, bed_analysis['total_beds_required'])
    dept_analysis = analyzer.get_department_analysis(df)
    
    # Print results
    print("\n" + "=" * 70)
    print("BED UTILIZATION ANALYSIS")
    print("=" * 70)
    print(f"Total beds required: {bed_analysis['total_beds_required']}")
    print(f"Average occupancy: {bed_analysis['average_occupancy']} patients")
    print(f"Occupancy rate: {bed_analysis['occupancy_rate_pct']}%")
    print(f"Peak occupancy: {bed_analysis['peak_occupancy']} (on {bed_analysis['peak_date']})")
    
    print("\n" + "=" * 70)
    print("ADMISSION PATTERNS")
    print("=" * 70)
    print(f"Total admissions: {admission_analysis['total_admissions']}")
    print(f"Average daily admissions: {admission_analysis['average_daily_admissions']}")
    print(f"Busiest day: {admission_analysis['busiest_day']} ({admission_analysis['admissions_on_busiest_day']} admissions)")
    
    print("\n" + "=" * 70)
    print("LENGTH OF STAY ANALYSIS")
    print("=" * 70)
    print(f"Average LOS: {los_analysis['average_los_days']} days")
    print(f"Median LOS: {los_analysis['median_los_days']} days")
    print(f"Range: {los_analysis['min_los_days']}-{los_analysis['max_los_days']} days")
    print(f"Readmitted patients avg LOS: {los_analysis['avg_los_readmitted_patients']} days")
    print(f"Non-readmitted patients avg LOS: {los_analysis['avg_los_non_readmitted_patients']} days")
    
    print("\n" + "=" * 70)
    print("STAFFING RECOMMENDATIONS")
    print("=" * 70)
    print(f"Total nurses: {staffing['recommended_total_nurses']} ({staffing['nurses_per_shift']} per shift)")
    print(f"Total physicians: {staffing['recommended_total_physicians']} ({staffing['physicians_per_shift']} per shift)")
    print(f"Support staff: {staffing['recommended_support_staff']} ({staffing['support_per_shift']} per shift)")
    
    print("\n" + "=" * 70)
    print("DEPARTMENT BREAKDOWN")
    print("=" * 70)
    print(pd.DataFrame(dept_analysis).T)
    
    analyzer.save_analysis()
