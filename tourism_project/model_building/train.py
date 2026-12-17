# for data manipulation
import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import make_column_transformer
from sklearn.pipeline import make_pipeline
# for model training, tuning, and evaluation
import xgboost as xgb
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import classification_report
# for model serialization
import joblib
import mlflow

mlflow.set_tracking_uri("http://localhost:5000")
mlflow.set_experiment("mlops-training-experiment")

# Xtrain/Xtest/ytrain/ytest are downloaded from the previous job's artifact
Xtrain = pd.read_csv("Xtrain.csv")
Xtest  = pd.read_csv("Xtest.csv")
ytrain = pd.read_csv("ytrain.csv").squeeze()
ytest  = pd.read_csv("ytest.csv").squeeze()

columns_to_drop = [col for col in ['Unnamed: 0', 'CustomerID'] if col in Xtrain.columns]
if columns_to_drop:
    Xtrain.drop(columns=columns_to_drop, inplace=True)

columns_to_drop = [col for col in ['Unnamed: 0', 'CustomerID'] if col in Xtest.columns]
if columns_to_drop:
    Xtest.drop(columns=columns_to_drop, inplace=True)

# List of numerical features in the dataset (excluding target variable itself)
numeric_features = [
    "Age",
    "CityTier",
    "DurationOfPitch",
    "NumberOfPersonVisiting",
    "NumberOfFollowups",
    "PreferredPropertyStar",
    "NumberOfTrips",
    "Passport",
    "PitchSatisfactionScore",
    "OwnCar",
    "NumberOfChildrenVisiting",
    "MonthlyIncome"
]

# List of ordinal categorical features
ordinal_features = ["Designation", "ProductPitched"]

# List of nominal categorical features
nominal_features = [
    "TypeofContact",
    "Occupation",
    "Gender",
    "MaritalStatus"
]

# Ensure all specified features exist in our dataframe
numeric_features = [f for f in numeric_features if f in Xtrain.columns]
ordinal_features = [f for f in ordinal_features if f in Xtrain.columns]
nominal_features = [f for f in nominal_features if f in Xtrain.columns]

# Set the class weight to handle class imbalance
class_weight = ytrain.value_counts()[0] / ytrain.value_counts()[1]

# Define explicit categories for OrdinalEncoder to ensure correct ranks
designation_categories = ['Manager','Senior Manager', 'AVP', 'VP', 'Executive']
product_categories = ['Basic', 'Standard', 'Deluxe', 'Super Deluxe', 'King']

# Filter to only the categories actually present in the training set
present_designations = [c for c in designation_categories if c in Xtrain['Designation'].unique()]
present_products = [c for c in product_categories if c in Xtrain['ProductPitched'].unique()]

from sklearn.preprocessing import OrdinalEncoder

ordinal_transformer = OrdinalEncoder(
    categories=[present_designations, present_products],
    handle_unknown='use_encoded_value',
    unknown_value=-1
)

# Define the preprocessing steps
preprocessor = make_column_transformer(
    (StandardScaler(), numeric_features),
    (ordinal_transformer, ordinal_features),
    (OneHotEncoder(handle_unknown="ignore"), nominal_features)
)

# Define base XGBoost model
xgb_model = xgb.XGBClassifier(scale_pos_weight=class_weight, random_state=42)

# Define hyperparameter grid
param_grid = {
    "xgbclassifier__n_estimators": [50, 75, 100, 125],
    "xgbclassifier__max_depth": [2, 3, 4],
    "xgbclassifier__colsample_bytree": [0.3, 0.5, 0.7],
    "xgbclassifier__colsample_bylevel": [0.3, 0.6, 0.8],
    "xgbclassifier__learning_rate": [0.01, 0.05, 0.2],
    "xgbclassifier__reg_lambda": [0.4, 0.6, 0.8],
}

# Model pipeline
model_pipeline = make_pipeline(preprocessor, xgb_model)

with mlflow.start_run():
    # Hyperparameter tuning
    grid_search = GridSearchCV(model_pipeline, param_grid, cv=5, n_jobs=-1)
    grid_search.fit(Xtrain, ytrain)

    # Log all parameter combinations and their mean test scores
    results = grid_search.cv_results_
    for i in range(len(results["params"])):
        param_set = results["params"][i]
        mean_score = results["mean_test_score"][i]
        std_score = results["std_test_score"][i]

        # Log each combination as a separate MLflow run
        with mlflow.start_run(nested=True):
            mlflow.log_params(param_set)
            mlflow.log_metric("mean_test_score", mean_score)
            mlflow.log_metric("std_test_score", std_score)

    # Log best parameters separately in main run
    mlflow.log_params(grid_search.best_params_)

    # Store and evaluate the best model
    best_model = grid_search.best_estimator_

    classification_threshold = 0.45

    y_pred_train_proba = best_model.predict_proba(Xtrain)[:, 1]
    y_pred_train = (y_pred_train_proba >= classification_threshold).astype(int)

    y_pred_test_proba = best_model.predict_proba(Xtest)[:, 1]
    y_pred_test = (y_pred_test_proba >= classification_threshold).astype(int)

    train_report = classification_report(ytrain, y_pred_train, output_dict=True)
    test_report = classification_report(ytest, y_pred_test, output_dict=True)

    mlflow.log_metrics({
        "train_accuracy": train_report["accuracy"],
        "train_precision": train_report["1"]["precision"],
        "train_recall": train_report["1"]["recall"],
        "train_f1-score": train_report["1"]["f1-score"],
        "test_accuracy": test_report["accuracy"],
        "test_precision": test_report["1"]["precision"],
        "test_recall": test_report["1"]["recall"],
        "test_f1-score": test_report["1"]["f1-score"]
    })
        # Save next to app.py so the Streamlit app can load it directly, and log
    # it as an MLflow artifact for traceability
    model_path = "tourism_project/deployment/best_tourism_model_v1.joblib"
    joblib.dump(best_model, model_path)
    mlflow.log_artifact(model_path, artifact_path="model")
    print(f"Model saved to {model_path}")
