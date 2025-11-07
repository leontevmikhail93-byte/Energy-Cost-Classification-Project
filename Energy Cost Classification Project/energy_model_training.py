import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder
import xgboost as xgb
import pickle

dataset = pd.read_csv('energy_consumption.csv')

print("Dataset analysis:")
print(f"Dataset dimensions: {dataset.shape}")
print(f"Columns: {dataset.columns.tolist()}")

print("\nData structure:")
print(dataset.info())

print("\nMissing values analysis:")
print(dataset.isnull().sum())

target_variable = 'energy_cost_category'
if target_variable not in dataset.columns:
    cost_column = 'total_energy_cost'
    if cost_column in dataset.columns:
        quantiles = dataset[cost_column].quantile([0.33, 0.66])
        def categorize_cost(value):
            if value <= quantiles.iloc[0]:
                return 'low'
            elif value <= quantiles.iloc[1]:
                return 'medium'
            else:
                return 'high'
        dataset[target_variable] = dataset[cost_column].apply(categorize_cost)
    else:
        numeric_columns = dataset.select_dtypes(include=[np.number]).columns
        if len(numeric_columns) > 0:
            cost_column = numeric_columns[0]
            quantiles = dataset[cost_column].quantile([0.33, 0.66])
            def categorize_cost(value):
                if value <= quantiles.iloc[0]:
                    return 'low'
                elif value <= quantiles.iloc[1]:
                    return 'medium'
                else:
                    return 'high'
            dataset[target_variable] = dataset[cost_column].apply(categorize_cost)

print(f"\nTarget variable distribution:")
print(dataset[target_variable].value_counts())

categorical_columns = dataset.select_dtypes(include=['object']).columns
label_encoders = {}
for column in categorical_columns:
    if column != target_variable:
        le = LabelEncoder()
        dataset[column] = le.fit_transform(dataset[column].astype(str))
        label_encoders[column] = le

if dataset[target_variable].dtype == 'object':
    target_encoder = LabelEncoder()
    dataset[target_variable] = target_encoder.fit_transform(dataset[target_variable])

feature_columns = [col for col in dataset.columns if col != target_variable]
X_data = dataset[feature_columns]
y_data = dataset[target_variable]

X_train, X_test, y_train, y_test = train_test_split(
    X_data, y_data, test_size=0.25, random_state=42, stratify=y_data
)

print(f"\nTraining dataset: {X_train.shape}")
print(f"Testing dataset: {X_test.shape}")

gb_model = GradientBoostingClassifier(
    n_estimators=150,
    learning_rate=0.1,
    max_depth=6,
    min_samples_split=4,
    min_samples_leaf=2,
    random_state=42,
    subsample=0.8
)

gb_model.fit(X_train, y_train)

y_pred_gb = gb_model.predict(X_test)
gb_accuracy = accuracy_score(y_test, y_pred_gb)
print(f"\nGradient Boosting accuracy: {gb_accuracy:.4f}")

xgb_model = xgb.XGBClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=5,
    random_state=42,
    subsample=0.9,
    colsample_bytree=0.8
)

xgb_model.fit(X_train, y_train)

y_pred_xgb = xgb_model.predict(X_test)
xgb_accuracy = accuracy_score(y_test, y_pred_xgb)
print(f"XGBoost accuracy: {xgb_accuracy:.4f}")

if xgb_accuracy >= gb_accuracy:
    final_model = xgb_model
    final_accuracy = xgb_accuracy
    print("Selected model: XGBoost")
else:
    final_model = gb_model
    final_accuracy = gb_accuracy
    print("Selected model: Gradient Boosting")

print("\nDetailed classification report:")
print(classification_report(y_test, y_pred_xgb))

conf_matrix = confusion_matrix(y_test, y_pred_xgb)
print("\nConfusion matrix:")
print(conf_matrix)

feature_importance = pd.DataFrame({
    'feature': feature_columns,
    'importance': final_model.feature_importances_
}).sort_values('importance', ascending=False)

print("\nTop 10 most important features:")
print(feature_importance.head(10))

with open('energy_model.pkl', 'wb') as model_file:
    pickle.dump(final_model, model_file)

with open('feature_columns.pkl', 'wb') as features_file:
    pickle.dump(feature_columns, features_file)

with open('label_encoders.pkl', 'wb') as encoders_file:
    pickle.dump(label_encoders, encoders_file)

if 'target_encoder' in locals():
    with open('target_encoder.pkl', 'wb') as encoder_file:
        pickle.dump(target_encoder, encoder_file)

print("\nModel training completed successfully")