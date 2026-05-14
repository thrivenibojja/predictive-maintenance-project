# Import Required Libraries
import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.model_selection import GridSearchCV

from sklearn.impute import SimpleImputer

from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import OneHotEncoder

from sklearn.compose import ColumnTransformer

from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression

from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
from sklearn.metrics import roc_auc_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import RocCurveDisplay

import joblib

# Generate Synthetic IoT Sensor Dataset
# Set random seed for reproducibility

np.random.seed(42)

# Total number of records

n_samples = 20000

# Randomly assign machine types

machine_types = np.random.choice(
    ["Compressor", "Pump", "Conveyor"],
    n_samples
)

# Create empty lists for sensor values

temperature = []
vibration = []
motor_speed = []
humidity = []
power_usage = []
hours_since_maintenance = []

# Generate machine-specific sensor data

for machine in machine_types:

    if machine == "Compressor":

        temperature.append(
            np.random.normal(85, 8)
        )

        vibration.append(
            np.random.normal(45, 6)
        )

        motor_speed.append(
            np.random.normal(1800, 150)
        )

        power_usage.append(
            np.random.normal(700, 80)
        )

    elif machine == "Pump":

        temperature.append(
            np.random.normal(70, 7)
        )

        vibration.append(
            np.random.normal(30, 5)
        )

        motor_speed.append(
            np.random.normal(1400, 120)
        )

        power_usage.append(
            np.random.normal(500, 60)
        )

    else:

        temperature.append(
            np.random.normal(60, 6)
        )

        vibration.append(
            np.random.normal(20, 4)
        )

        motor_speed.append(
            np.random.normal(1200, 100)
        )

        power_usage.append(
            np.random.normal(350, 50)
        )

    humidity.append(
        np.random.normal(50, 10)
    )

    hours_since_maintenance.append(
        np.random.randint(1, 500)
    )

# Create final DataFrame

df = pd.DataFrame({

    "machine_id":
        np.arange(1, n_samples + 1),

    "machine_type":
        machine_types,

    "temperature":
        temperature,

    "vibration":
        vibration,

    "motor_speed":
        motor_speed,

    "humidity":
        humidity,

    "power_usage":
        power_usage,

    "hours_since_maintenance":
        hours_since_maintenance
})

# Display first 5 rows

df.head()

# Create Machine Failure Logic
# Failure depends on multiple machine conditions

failure_score = (

    0.35 *
    (df["temperature"] > 90)

    +

    0.30 *
    (df["vibration"] > 50)

    +

    0.20 *
    (
        df["hours_since_maintenance"] > 400
    )

    +

    0.15 *
    (df["power_usage"] > 750)

    +

    0.25 *
    (
        (
            df["temperature"] > 90
        )
        &
        (
            df["vibration"] > 50
        )
    )

    +

    0.20 *
    (
        (
            df["power_usage"] > 750
        )
        &
        (
            df["hours_since_maintenance"] > 400
        )
    )
)

# Add small random noise for realism

failure_probability = (
    failure_score +
    np.random.normal(0, 0.15, n_samples)
)

# Create target variable
# 1 = Failure
# 0 = Normal

df["failure"] = (
    failure_probability > 0.5
).astype(int)

# Simulate Time-Dependent Machine Degradation

# Increase sensor values based on maintenance delay

df["temperature"] += (
    df["hours_since_maintenance"] * 0.03
)

df["vibration"] += (
    df["hours_since_maintenance"] * 0.015
)

df["power_usage"] += (
    df["hours_since_maintenance"] * 0.02
)

# Add missing values to simulate real-world sensor issues
df["vibration_to_speed_ratio"] = (
    df["vibration"] /
    df["motor_speed"]
)

df["power_efficiency"] = (
    df["power_usage"] /
    df["motor_speed"]
)

df["temp_vibration_interaction"] = (
    df["temperature"] *
    df["vibration"]
)

df["maintenance_risk"] = (
    df["hours_since_maintenance"] *
    df["temperature"]
)

# Feature Engineering
# Create derived features for improved prediction performance
df["vibration_to_speed_ratio"] = (
    df["vibration"] /
    df["motor_speed"]
)

df["power_efficiency"] = (
    df["power_usage"] /
    df["motor_speed"]
)

df["temp_vibration_interaction"] = (
    df["temperature"] *
    df["vibration"]
)

df["maintenance_risk"] = (
    df["hours_since_maintenance"] *
    df["temperature"]
)

# Save dataset as CSV file

df.to_csv(
    "../data/machine_data.csv",
    index=False
)

# Load dataset

df = pd.read_csv(
    "../data/machine_data.csv"
)

# Separate input features and target column

X = df.drop("failure", axis=1)
y = df["failure"]

# Define Numerical and Categorical Features
numeric_features = [
    "temperature",
    "vibration",
    "motor_speed",
    "humidity",
    "power_usage",
    "hours_since_maintenance",
    "vibration_to_speed_ratio",
    "power_efficiency"
]

categorical_features = [
    "machine_type"
]

# Handle missing values and scale numerical features

numeric_transformer = Pipeline(
    steps=[

        (
            "imputer",
            SimpleImputer(
                strategy="mean"
            )
        ),

        (
            "scaler",
            StandardScaler()
        )
    ]
)


# Categorical Data Preprocessing Pipeline
# Handle missing values and encode categorical features

categorical_transformer = Pipeline(
    steps=[

        (
            "imputer",
            SimpleImputer(
                strategy="most_frequent"
            )
        ),

        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore"
            )
        )
    ]
)

# Combine Numerical and Categorical Pipelines
preprocessor = ColumnTransformer(
    transformers=[

        (
            "num",
            numeric_transformer,
            numeric_features
        ),

        (
            "cat",
            categorical_transformer,
            categorical_features
        )
    ]
)

# Split Dataset into Training and Testing Sets
X_train, X_test, y_train, y_test = train_test_split( X, y,
 test_size=0.2,
 random_state=42,stratify=y
)

# Train Logistic Regression Model
log_model = Pipeline(
    steps=[

        (
            "preprocessor",
            preprocessor
        ),

        (
            "classifier",
            LogisticRegression(
                max_iter=1000
            )
        )
    ]
)
# Train Logistic Regression model
log_model.fit(
    X_train,
    y_train
)

# Train Random Forest Model
rf_model = Pipeline(
    steps=[

        (
            "preprocessor",
            preprocessor
        ),

        (
            "classifier",
            RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    min_samples_split=10,
    class_weight="balanced",
    random_state=42
)
        )
    ]
)

rf_model.fit(
    X_train,
    y_train
)

# XGBoost is an advanced boosting algorithm
# used for high-performance classification
xgb_model = Pipeline(
    steps=[

        (
            "preprocessor",
            preprocessor
        ),

        (
            "classifier",

            XGBClassifier(

                n_estimators=300,

                learning_rate=0.05,

                max_depth=8,

                subsample=0.8,

                colsample_bytree=0.8,

                random_state=42
            )
        )
    ]
)

xgb_model.fit(
    X_train,
    y_train
)

# Hyperparameter Tuning using GridSearchCV
# Define parameter combinations for tuning
param_grid = {

    "classifier__n_estimators":
        [100, 200],

    "classifier__max_depth":
        [5, 10]
}

grid_search = GridSearchCV(

    rf_model,

    param_grid,

    cv=3,

    scoring="f1",

    n_jobs=-1
)

grid_search.fit(
    X_train,
    y_train
)

best_model = grid_search.best_estimator_

# Predict failure probabilities
y_prob = best_model.predict_proba(X_test)[:, 1]

y_pred = (y_prob > 0.6).astype(int)

# Calculate evaluation metrics
accuracy = accuracy_score(
    y_test,
    y_pred
)

precision = precision_score(
    y_test,
    y_pred
)

recall = recall_score(
    y_test,
    y_pred
)

f1 = f1_score(
    y_test,
    y_pred
)

roc_auc = roc_auc_score(
    y_test,
    y_prob
)

print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)
print("ROC AUC:", roc_auc)


# Compare Multiple Models
# ============================================================

models = {

    "Logistic Regression": log_model,

    "Random Forest": rf_model,

    "XGBoost": xgb_model
}

results = []

for name, model in models.items():

    y_pred_model = model.predict(X_test)

    y_prob_model = model.predict_proba(X_test)[:, 1]

    results.append({

        "Model": name,

        "Accuracy":
            accuracy_score(
                y_test,
                y_pred_model
            ),

        "Precision":
            precision_score(
                y_test,
                y_pred_model
            ),

        "Recall":
            recall_score(
                y_test,
                y_pred_model
            ),

        "F1 Score":
            f1_score(
                y_test,
                y_pred_model
            ),

        "ROC-AUC":
            roc_auc_score(
                y_test,
                y_prob_model
            )
    })

results_df = pd.DataFrame(results)

# Confusion Matrix Visualization
cm = confusion_matrix(
    y_test,
    y_pred
)

plt.figure(figsize=(6,5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.title("Confusion Matrix")

plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.savefig(
    "../images/confusion_matrix.png"
)
plt.show()

# ROC Curve Visualization
RocCurveDisplay.from_estimator(
    best_model,
    X_test,
    y_test
)

plt.title("ROC Curve")

plt.savefig(
    "../images/roc_curve.png"
)

plt.show()

# Extract feature names after preprocessing
feature_names = (

    numeric_features

    +

    list(

        best_model.named_steps[
            "preprocessor"
        ]

        .named_transformers_["cat"]

        .named_steps["encoder"]

        .get_feature_names_out(
            categorical_features
        )
    )
)
# Extract feature importance scores
importances = (

    best_model.named_steps[
        "classifier"
    ]

    .feature_importances_
)
# Create feature importance DataFrame
feature_importance_df = pd.DataFrame({

    "Feature":
        feature_names,

    "Importance":
        importances
})

feature_importance_df = (
    feature_importance_df
    .sort_values(
        by="Importance",
        ascending=False
    )
)
# Display top important features
print(
    feature_importance_df.head(10)
)

# Plot top important features
plt.figure(figsize=(10,6))

sns.barplot(
    data=feature_importance_df.head(10),
    x="Importance",
    y="Feature"
)

plt.title("Top 10 Important Features")

plt.savefig(
    "../images/feature_importance.png"
)

plt.show()

# Save Final Trained Model
joblib.dump(
    best_model,
    "../models/best_machine_failure_model.pkl"
)