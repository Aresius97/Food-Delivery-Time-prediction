import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

df = pd.read_csv('Food_Delivery_Times.csv')

print("Missing values:")
print(df.isnull().sum())
print()

X = df.drop(['Delivery_Time_min', 'Order_ID'], axis=1)
y = df['Delivery_Time_min']

for col in X.columns:
    if X[col].dtype == 'object':
        X[col].fillna(X[col].mode()[0], inplace=True)
    else:
        X[col].fillna(X[col].median(), inplace=True)

print(f"Target variable (Delivery_Time_min) stats:")
print(y.describe())
print()

categorical_cols = X.select_dtypes(include=['object']).columns
print(f"Categorical columns: {list(categorical_cols)}")

label_encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col])
    label_encoders[col] = le
    print(f"{col} classes: {le.classes_}")

print()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.2,      # 20% for testing
    random_state=42     # for reproducibility
)

print(f"Train set size: {len(X_train)}")
print(f"Test set size: {len(X_test)}")
print()

model = RandomForestRegressor(n_estimators=100, random_state=42)


kfold = KFold(n_splits=5, shuffle=True, random_state=42)


cv_neg_mse = cross_val_score(
    model, X_train, y_train, 
    cv=kfold, 
    scoring='neg_mean_squared_error'
)
cv_rmse = np.sqrt(-cv_neg_mse)

# MAE
cv_neg_mae = cross_val_score(
    model, X_train, y_train, 
    cv=kfold, 
    scoring='neg_mean_absolute_error'
)
cv_mae = -cv_neg_mae

# R²
cv_r2 = cross_val_score(
    model, X_train, y_train, 
    cv=kfold, 
    scoring='r2'
)

print("="*50)
print("K-FOLD CROSS-VALIDATION RESULTS (on training set)")
print("="*50)
print(f"RMSE per fold: {cv_rmse}")
print(f"Mean CV RMSE: {cv_rmse.mean():.2f} minutes")
print(f"Std CV RMSE: {cv_rmse.std():.2f} minutes")
print()
print(f"MAE per fold: {cv_mae}")
print(f"Mean CV MAE: {cv_mae.mean():.2f} minutes")
print(f"Std CV MAE: {cv_mae.std():.2f} minutes")
print()
print(f"R² per fold: {cv_r2}")
print(f"Mean CV R²: {cv_r2.mean():.4f}")
print(f"Std CV R²: {cv_r2.std():.4f}")
print()

model.fit(X_train, y_train)


y_pred = model.predict(X_test)


test_rmse = np.sqrt(mean_squared_error(y_test, y_pred))
test_mae = mean_absolute_error(y_test, y_pred)
test_r2 = r2_score(y_test, y_pred)

print("="*50)
print("FINAL TEST SET EVALUATION")
print("="*50)
print(f"Test RMSE: {test_rmse:.2f} minutes")
print(f"Test MAE: {test_mae:.2f} minutes")
print(f"Test R²: {test_r2:.4f}")
print()


comparison = pd.DataFrame({
    'Actual': y_test.values[:10],
    'Predicted': y_pred[:10],
    'Error': y_test.values[:10] - y_pred[:10]
})
print("Sample predictions:")
print(comparison)
print()

print("="*50)
print("FEATURE IMPORTANCE")
print("="*50)
feature_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=False)

print(feature_importance)
print()

print("="*50)
print("BASELINE COMPARISON - Linear Regression")
print("="*50)

lr_model = LinearRegression()
lr_cv_rmse = np.sqrt(-cross_val_score(
    lr_model, X_train, y_train, 
    cv=kfold, 
    scoring='neg_mean_squared_error'
))

print(f"Linear Regression CV RMSE: {lr_cv_rmse.mean():.2f} minutes")
print(f"Random Forest CV RMSE: {cv_rmse.mean():.2f} minutes")
print(f"Improvement: {lr_cv_rmse.mean() - cv_rmse.mean():.2f} minutes")