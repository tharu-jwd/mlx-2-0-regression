import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

# Load data
train_df = pd.read_csv('train.csv')
test_df = pd.read_csv('test.csv')

print(f"Train shape: {train_df.shape}")
print(f"Test shape: {test_df.shape}")

def preprocess_features(df):
    # Handle Timestamp
    df['publication_timestamp'] = pd.to_datetime(df['publication_timestamp'])
    df['release_year'] = df['publication_timestamp'].dt.year
    df['release_month'] = df['publication_timestamp'].dt.month
    df['release_day'] = df['publication_timestamp'].dt.day
    
    # Drop non-predictive columns 
    cols_to_drop = ['id', 'publication_timestamp', 'track_identifier', 'creator_collective', 
                    'composition_label_0', 'composition_label_1', 'composition_label_2', 'lunar_phase', 'weekday_of_release']
    
    # Only drop columns that exist (target isn't in test)
    existing_drops = [c for c in cols_to_drop if c in df.columns]
    return df.drop(columns=existing_drops)

train_processed = preprocess_features(train_df.copy())
test_processed = preprocess_features(test_df.copy())

X = train_processed.drop(columns=['target'])
y = train_processed['target']

# get column types
num_cols = X.select_dtypes(include=['int64', 'float64']).columns
cat_cols = X.select_dtypes(include=['object']).columns

print(f"Numerical columns: {len(num_cols)}")
print(f"Categorical columns: {len(cat_cols)}")

# Define transformations
num_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median'))
])

cat_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(transformers=[
    ('num', num_transformer, num_cols),
    ('cat', cat_transformer, cat_cols)
])

# Split into Train and Validation sets
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

def evaluate_model(y_true, y_pred, model_name):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    print(f"--- {model_name} Metrics ---")
    print(f"RMSE: {rmse:.4f}")
    print(f"MAE:  {mae:.4f}")
    print(f"R2:   {r2:.4f}\n")
    return rmse

# Approach 1: Linear Regression 
lr_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', LinearRegression())
])

lr_pipeline.fit(X_train, y_train)
lr_preds = lr_pipeline.predict(X_val)
evaluate_model(y_val, lr_preds, "Linear Regression")

# Approach 2: Random Forest Regressor 
rf_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1))
])

rf_pipeline.fit(X_train, y_train)
rf_preds = rf_pipeline.predict(X_val)
evaluate_model(y_val, rf_preds, "Random Forest")

# Generate Kaggle Submission using the best model 
# Re-train on full data for best results
rf_pipeline.fit(X, y)
final_predictions = rf_pipeline.predict(test_processed)

submission = pd.DataFrame({
    'id': test_df['id'],
    'target': final_predictions
})

submission.to_csv('submission.csv', index=False)
