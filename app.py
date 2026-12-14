import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="Toyota Corolla Price Predictor", layout="centered")
st.title("Toyota Corolla Price Predictor (MLR)")
st.write("Car details ichi estimated price chudandi.")


@st.cache_data
def load_and_train():
    df = pd.read_csv("ToyotaCorolla - MLR.csv")
    df = df.drop_duplicates()
    if "Cylinders" in df.columns:
        df = df.drop(columns=["Cylinders"])

    df_encoded = pd.get_dummies(df, columns=["Fuel_Type"], drop_first=True)
    X = df_encoded.drop(columns=["Price"])
    y = df_encoded["Price"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    return model, X.columns.tolist(), df, r2, rmse


model, feature_cols, df, r2, rmse = load_and_train()

st.info(f"Model R² Score: **{r2:.4f}** | RMSE: **{rmse:.2f}**")

age = st.number_input(
    "Age (Months - Age_08_04)", min_value=1, max_value=120, value=40
)
km = st.number_input(
    "Kilometers Driven (KM)", min_value=1, max_value=300000, value=60000
)
fuel_type = st.selectbox(
    "Fuel Type", options=sorted(df["Fuel_Type"].dropna().unique())
)
hp = st.number_input(
    "Horsepower (HP)", min_value=50, max_value=250, value=int(df["HP"].median())
)
cc = st.number_input(
    "Engine CC", min_value=1000, max_value=3000, value=int(df["cc"].median())
)
door_options = sorted(df["Doors"].dropna().unique())
doors = st.selectbox(
    "Doors",
    options=door_options,
    index=2 if len(door_options) > 2 else 0,
)
gears = st.selectbox(
    "Gears", options=sorted(df["Gears"].dropna().unique()), index=0
)
weight = st.number_input(
    "Weight (kg)", min_value=800, max_value=2000, value=int(df["Weight"].median())
)
automatic = st.selectbox(
    "Automatic Transmission",
    options=[0, 1],
    format_func=lambda x: "Yes (1)" if x == 1 else "No (0)",
)

if st.button("Predict Price"):
    input_dict = {col: 0 for col in feature_cols}

    for key, val in {
        "Age_08_04": age,
        "KM": km,
        "HP": hp,
        "Automatic": automatic,
        "cc": cc,
        "Doors": doors,
        "Gears": gears,
        "Weight": weight,
    }.items():
        if key in input_dict:
            input_dict[key] = val

    fuel_col = f"Fuel_Type_{fuel_type}"
    if fuel_col in input_dict:
        input_dict[fuel_col] = 1

    input_df = pd.DataFrame([input_dict])[feature_cols]
    prediction = model.predict(input_df)[0]
    st.success(f"Estimated Car Price: **${prediction:,.2f}**")