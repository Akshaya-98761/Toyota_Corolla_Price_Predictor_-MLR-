# DS Assignment 7: Multiple Linear Regression (Toyota Corolla)
## Live Web App
- **Streamlit App URL:** [https://toyota-corolla-price-prediction-tab.streamlit.app](https://toyoto-corollo-price-prediction-tab.streamlit.app/)
## Overview
This project builds a Multiple Linear Regression (MLR) model to predict the selling price of used Toyota Corolla cars based on features like age, kilometers driven, fuel type, horsepower, and weight.

## Files in this Repository
- `ToyotaCorolla - MLR.csv` — Raw dataset
- `DS_Assignment_7_MLR.ipynb` — Jupyter Notebook with EDA, preprocessing, model training, and evaluation
- `requirements.txt` — Python dependencies

## Workflow Summary
1. **Data Cleaning:** Removed duplicate rows and dropped constant columns (`Cylinders`).
2. **EDA:** Analyzed feature distributions and correlations with `Price`.
3. **Preprocessing:** Applied One-Hot Encoding on `Fuel_Type` and split data into 80% training and 20% testing sets.
4. **Model & Evaluation:** Trained `LinearRegression` and evaluated performance using R² Score, RMSE, and MAE.

## How to Run
pip install -r requirements.txt
jupyter notebook DS_Assignment_7_MLR.ipynb
## screen shots

### toyoto_corollo_prediction tab

<img width="921" height="455" alt="Screenshot 2026-12-14 133309" src="https://github.com/user-attachments/assets/279d0f9c-b31d-4e76-bca3-624d56061f1d" />
<img width="918" height="446" alt="Screenshot 2026-12-14 133342" src="https://github.com/user-attachments/assets/219f00d2-008a-4059-b540-5f49d56357fe" />

