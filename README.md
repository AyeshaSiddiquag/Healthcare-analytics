# Healthcare Analytics Platform

Comprehensive analytics system for hospital operations, patient outcomes, and cost analysis.

## Overview

This platform provides end-to-end analytics for healthcare operations:

- **Patient Readmission Prediction**: ML models to identify high-risk patients
- **Hospital Operations Optimization**: Bed utilization, admission patterns, staffing recommendations
- **Cost-Outcome Analysis**: Understanding cost drivers and optimization opportunities

## Features

### 1. Patient Data Generation
- Realistic synthetic patient records (2,000+ patients)
- Clinical attributes: age, diagnosis, comorbidities, medications
- Outcomes: readmission status, length of stay, hospital charges

### 2. Readmission Risk Prediction
- Multiple ML models (Logistic Regression, Random Forest)
- Ensemble voting for robust predictions
- Risk stratification (Low/Moderate/High/Very High)

### 3. Hospital Operations Analysis
- Bed utilization tracking and forecasting
- Admission pattern analysis
- Length of stay optimization
- Staffing requirement calculations

### 4. Cost Analysis
- Cost driver identification
- Cost-outcome relationship analysis
- Patient segmentation by cost tier
- Optimization opportunities

## Installation

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

