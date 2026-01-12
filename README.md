 🚚 Food Delivery Time Prediction System

Predicting delivery times with machine learning to optimize logistics operations.

Business Impact
- 10.77 minutes RMSE on unseen data (within ±8 minutes average error)
- 0.74 R^2 - explains 74% of delivery time variance
- Identified distance (68%) and preparation time (15%) as key drivers
- 4% improvement over linear regression baseline

Problem Statement
Delivery companies struggle with accurate ETAs. Late deliveries hurt customer satisfaction while early arrivals waste driver time. This project predicts delivery times to optimize logistics operations.

 Dataset
- Size:  1,000 delivery records
- Features:  8 predictive features
- Target:  Delivery time in minutes
- Split:  800 train / 200 test (80/20)

Features:
1. Distance_km (continuous)
2. Weather (categorical: Sunny, Rainy, Snow)
3. Traffic_level (ordinal: Low, Medium, High)
4. Time_of_Day (categorical)
5. Vehicle_Type (categorical)
6. Preparation_Time_min (continuous)
7. Courier_Experience_yrs (continuous)
8. Order_ID (identifier)

Methodology

 1. Exploratory Data Analysis
- Distribution analysis of all features
- Correlation heatmaps
- Outlier detection and treatment
- Missing value analysis (none found)

 2. Feature Engineering
- Created time-based features (hour of day, weekend flag)
- Scaled numerical features
- One-hot encoded categorical variables
- Feature selection based on correlation analysis

 3. Model Development
Models Compared:
1. Linear Regression (baseline)
2. Random Forest Regressor
3. Gradient Boosting Regressor
4. XGBoost Regressor
5. Support Vector Regressor

Final Model: Random Forest Regressor
- Best balance of performance and interpretability
- Handles non-linear relationships well
- Provides feature importance scores

 4. Validation Strategy
- 5-fold cross-validation on training set
- Holdout test set (20%) for final evaluation
- Metrics: RMSE, MAE, R²

 Results

Cross-Validation Performance (5-fold)
| Metric | Mean      | Std       |
|--------|-----------|-----------|
| RMSE   | 12.30 min | ±1.04 min |
| MAE**  | 8.21 min  | ±0.61 min |
|  R^2   | 0.69 min  | ±0.05     |

Final Test Performance
| Metric | Score         |
|--------|---------------|
|  RMSE  | 10.77 minutes |
|  MAE   | 7.48 minutes  |
|  R^2   | 0.7413 minutes|

Feature Importance
| Feature                | Importance |
|------------------------|------------|
| Distance_km            | 68.35%     |
| Preparation_Time_min   | 14.62%     |
| Order_ID               | 6.48%      |
| Courier_Experience_yrs | 3.61%      |
| Weather                | 2.43%      |
| Traffic_level          | 2.14%      |
| Time_of_Day            | 1.28%      |
| Vehicle_Type           | 1.09%      |

Sample Predictions
| Actual | Predicted | Error |
|--------|-----------|-------|
| 32 min | 37.47 min | -5.47 |
| 68 min | 67.64 min | +0.36 |
| 39 min | 38.79 min | +0.21 |
| 44 min | 43.45 min | +0.55 |
| 85 min | 78.49 min | +6.51 |

