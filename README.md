# DS Assignment 7: Multiple Linear Regression (Toyota Corolla)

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
```bash
pip install -r requirements.txt
jupyter notebook DS_Assignment_7_MLR.ipynb