# Air Quality Index Classification - Project Report

## Objective
Classify air quality into 6 categories (Good, Satisfactory, Moderate, Poor, Very Poor, Severe) using machine learning based on air pollutant concentrations.

## Dataset
- **Source**: Kaggle - Air Quality Data in India (city_day.csv)
- **Samples**: 15,558 (after cleaning)
- **Features**: 8 pollutants (PM2.5, PM10, NO, NO2, NOx, CO, SO2, O3)
- **Target**: 6 AQI categories
- **Missing Values**: Handled by dropping rows with NaN target, mean imputation for numeric columns

## Methodology
1. **Data Cleaning**: Remove rows with missing target, fill numeric columns with mean
2. **Feature Selection**: Select 8 key pollutants as features
3. **Encoding**: Convert categorical AQI_Bucket to numeric labels
4. **Train-Test Split**: 80-20 split, stratified on target
5. **Model Training**: 
   - Decision Tree (max_depth=10)
   - Random Forest (100 trees)
   - KNN (k=5, with StandardScaler)

## Results
**Best Model: Random Forest**
- Test Accuracy: **81.84%**
- Top Features: PM10 (33.63%), PM2.5 (28.74%), CO (11.54%)

| Model | Test Accuracy |
|-------|--------------|
| Decision Tree | 79.02% |
| Random Forest | 81.84% |
| KNN | 78.95% |

## Conclusion
The Random Forest classifier successfully predicts air quality categories with 81.84% accuracy. PM10 and PM2.5 are identified as the most important features, confirming their role as primary air quality indicators. The model demonstrates excellent generalization with minimal overfitting.

---
**Student**: Harsh Dhiman | **Enrollment**: 05013215723 | **Institution**: GTBIT
