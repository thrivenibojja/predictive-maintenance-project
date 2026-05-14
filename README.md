# Predictive Maintenance using Machine Learning

## Description of Dataset Generation Logic

Synthetic IoT sensor data was generated using NumPy and Pandas for three machine types:
- Compressor
- Pump
- Conveyor

Each machine type was assigned different operational behavior using:
- temperature
- vibration
- motor speed
- power usage

Machine failure conditions were created using logical industrial rules such as:
- high temperature
- excessive vibration
- delayed maintenance
- high power consumption

Time-dependent degradation was simulated by increasing temperature, vibration, and power usage based on maintenance delay.

Missing values were also introduced to simulate real-world sensor and communication failures.

# Explanation of Preprocessing and Feature Engineering

## Preprocessing

The preprocessing pipeline included:
- Missing value imputation using SimpleImputer
- Feature scaling using StandardScaler
- Categorical encoding using OneHotEncoder
- Column-wise preprocessing using ColumnTransformer

## Feature Engineering

The following derived features were created:
- vibration_to_speed_ratio
- power_efficiency
- temp_vibration_interaction
- maintenance_risk

These engineered features improved the model’s ability to detect machine failure patterns.


# Model Comparison Table with Metrics

| Model               | Accuracy  | Precision |   Recall  | F1 Score  |  ROC-AUC  |

| Logistic Regression | 0.88850   | 0.806020  | 0.726633  | 0.764271  | 0.952339  |
| Random Forest       | 0.90850   | 0.776119  |  0.888442 | 0.828491  | 0.968390  |
| XGBoost             | 0.91375   | 0.836439  | 0.812060  | 0.824069  | 0.968855  |

---

# Graphs and Observations

## Confusion Matrix

![Confusion Matrix](images/confusion_matrix.png)


## ROC Curve

![ROC Curve](images/roc_curve.png)


## Feature Importance

![Feature Importance](images/feature_importance.png)


# Observations

- Ensemble models outperformed Logistic Regression.
- Temperature and vibration were highly influential features.
- Feature engineering improved predictive performance.
- Recall was prioritized to reduce missed machine failures.
- XGBoost and Random Forest handled nonlinear relationships effectively.