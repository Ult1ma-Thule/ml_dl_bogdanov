import numpy as np
import pandas as pd
from pathlib import Path
import boto3
import pickle
import os

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


S3_BUCKET = "mlops26-course-bucket"
S3_KEY = "prepared/train.csv"

ACCESS_KEY = os.getenv("ACCESS_KEY")
KEY_ID = os.getenv("KEY_ID")

s3 = boto3.client(
    "s3",
    endpoint_url="https://storage.yandexcloud.net",
    aws_access_key_id=KEY_ID,
    aws_secret_access_key=ACCESS_KEY,
    region_name="ru-central1",
)

response = s3.get_object(Bucket=S3_BUCKET, Key=S3_KEY)
df = pd.read_csv(response["Body"])

df = df.drop(columns=['snapshot_date', 'listing_id'])
lower_bound = df['price'].quantile(0.025)
upper_bound = df['price'].quantile(0.975)
df = df[(df['price'] >= lower_bound) &(df['price'] <= upper_bound)]
df = df.reset_index(drop=True)

low_count_values = df['property_type'].value_counts()[df['property_type'].value_counts() <50].index
df.loc[df['property_type'].isin(low_count_values), 'property_type'] = 'Other'

X = df.drop(columns=['price'])
y = df['price']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

num_cols = X_train.select_dtypes(include=['int64', 'float64']).columns.tolist()
cat_cols = X_train.select_dtypes(include=['object', 'str']).columns.tolist()

numeric_transformer = Pipeline(steps=[('imputer', SimpleImputer(strategy='median')), ('scaler', StandardScaler())])
categorical_transformer = Pipeline(steps=[('imputer', SimpleImputer(strategy='most_frequent')),('encoder', OneHotEncoder(handle_unknown='ignore', drop='first'))])

preprocessor = ColumnTransformer(transformers=[('num', numeric_transformer, num_cols), ('cat', categorical_transformer, cat_cols)])

pipeline = Pipeline(steps=[('preprocessor', preprocessor), ('model', RandomForestRegressor(random_state=42,n_jobs=1))])

param_grid = {
    'model__n_estimators': [100, 200, 400, 800],
    'model__max_depth': [None, 10, 20],
    'model__min_samples_split': [2, 5],
    'model__min_samples_leaf': [1, 2, 4]
}

grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    scoring='neg_mean_absolute_error',
    cv=5,
    n_jobs=-1,
    verbose=1
)

grid_search.fit(X_train, y_train)

print('Лучшие параметры:', grid_search.best_params_)
print('Лучший MAE на CV:', -grid_search.best_score_)

best_pipeline = grid_search.best_estimator_

y_pred = best_pipeline.predict(X_test)

print('MAE:', mean_absolute_error(y_test, y_pred))
print('RMSE:', mean_squared_error(y_test, y_pred) ** 0.5)
print('R2:', r2_score(y_test, y_pred))

model_path = Path("models/model.pkl")
model_path.parent.mkdir(parents=True, exist_ok=True)

with open(model_path, 'wb') as file:
    pickle.dump(best_pipeline, file)

with open('model.pkl', 'wb') as file:
    pickle.dump(best_pipeline, file)

