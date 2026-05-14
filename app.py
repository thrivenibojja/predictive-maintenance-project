import streamlit as st
import pandas as pd
import joblib

model = joblib.load(
    "models/best_machine_failure_model.pkl"
)

st.title("Machine Failure Prediction Dashboard")

machine_type = st.selectbox(
    "Machine Type",
    ["Compressor", "Pump", "Conveyor"]
)

temperature = st.slider(
    "Temperature",
    20,
    150,
    80
)

vibration = st.slider(
    "Vibration",
    1,
    100,
    40
)

motor_speed = st.slider(
    "Motor Speed",
    500,
    3000,
    1500
)

humidity = st.slider(
    "Humidity",
    10,
    100,
    50
)

power_usage = st.slider(
    "Power Usage",
    100,
    1000,
    500
)

hours_since_maintenance = st.slider(
    "Hours Since Maintenance",
    1,
    500,
    100
)

vibration_to_speed_ratio = (
    vibration / motor_speed
)

power_efficiency = (
    power_usage / motor_speed
)

temp_vibration_interaction = (
    temperature * vibration
)

maintenance_risk = (
    hours_since_maintenance *
    temperature
)

input_data = pd.DataFrame({

    "machine_id": [1],

    "machine_type":
        [machine_type],

    "temperature":
        [temperature],

    "vibration":
        [vibration],

    "motor_speed":
        [motor_speed],

    "humidity":
        [humidity],

    "power_usage":
        [power_usage],

    "hours_since_maintenance":
        [hours_since_maintenance],

    "vibration_to_speed_ratio":
        [vibration_to_speed_ratio],

    "power_efficiency":
        [power_efficiency],

    "temp_vibration_interaction":
        [temp_vibration_interaction],

    "maintenance_risk":
        [maintenance_risk]
})

probability = model.predict_proba(
    input_data
)[0][1]

prediction = int(probability > 0.6)

st.subheader("Prediction Result")

if prediction == 1:

    st.error(
        f"High Failure Risk Detected ({probability:.2%})"
    )

else:

    st.success(
        f"Machine Operating Normally ({1-probability:.2%})"
    )