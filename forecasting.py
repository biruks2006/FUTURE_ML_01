import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import RandomizedSearchCV

# --- STEP 1: LOADING & INDEXING ---
def load_data():
    df = pd.read_csv('train.csv')
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values(by='date')
    return df

# --- STEP 2: TIME-BASED FEATURE ENGINEERING ---
def create_time_features(df):
    df['day_of_week'] = df['date'].dt.dayofweek
    df['month'] = df['date'].dt.month
    df['year'] = df['date'].dt.year
    df['day_of_year'] = df['date'].dt.dayofyear
    return df

# --- STEP 3: STORE-LEVEL LAGS ---
def create_lags(df, target_col='units_sold'):
    store_grouped = df.groupby('store_id')[target_col]
    df['lag_1'] = store_grouped.shift(1).fillna(0)
    df['rolling_mean_7'] = store_grouped.transform(lambda x: x.shift(1).rolling(window=7, min_periods=1).mean()).fillna(0)
    return df

# --- STEP 4: DATA PREPARATION & ENCODING ---
def prepare_data(df):
    le = LabelEncoder()
    df['brand_encoded'] = le.fit_transform(df['brand'])
    df['cat_encoded'] = le.fit_transform(df['product_category'])
    
    features = [
        'store_id', 'product_id', 'day_of_week', 'month', 'year', 'day_of_year',
        'lag_1', 'rolling_mean_7', 'product_price', 'cost_price', 
        'inflation_rate', 'competitor_price', 'brand_encoded', 'cat_encoded'
    ]
    
    split_idx = int(len(df) * 0.8)
    train = df.iloc[:split_idx]
    test = df.iloc[split_idx:]
    
    return train, test, features

# --- STEP 5: MODEL TRAINING & VISUALIZATION ---
def train_and_visualize(train, test, features):
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(train[features], train['units_sold'])
    preds = model.predict(test[features])
    
    # Feature Importance
    importances = pd.Series(model.feature_importances_, index=features).sort_values()
    plt.figure(figsize=(10, 6))
    importances.plot(kind='barh', color='skyblue')
    plt.title('Key Sales Drivers')
    plt.show()
    
    return model, preds

# --- STEP 6: HYPERPARAMETER TUNING (The Final Requirement) ---
def tune_model(train, features):
    """
    Searches for the best model settings to improve accuracy.
    """
    param_grid = {
        'n_estimators': [50, 100, 200],
        'max_depth': [None, 10, 20],
        'min_samples_split': [2, 5, 10]
    }
    
    rf = RandomForestRegressor(random_state=42)
    # Using RandomizedSearch to save time while finding better params
    search = RandomizedSearchCV(rf, param_grid, n_iter=5, cv=3, random_state=42)
    search.fit(train[features], train['units_sold'])
    
    return search.best_estimator_

# --- EXECUTION FLOW ---
df = load_data()
df = create_time_features(df)
df = create_lags(df)
train_set, test_set, features_list = prepare_data(df)

# Initial Training
base_model, initial_preds = train_and_visualize(train_set, test_set, features_list)

# Final Tuning
best_model = tune_model(train_set, features_list)
final_preds = best_model.predict(test_set[features_list])

# --- PREVIOUS VERIFICATIONS (Commented for GitHub) ---
print(f"MAE: {mean_absolute_error(test_set['units_sold'], initial_preds)}")