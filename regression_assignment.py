
# -*- coding: utf-8 -*-
# تمرین تحلیل آماری داده‌ها
# فصل دوم: تحلیل رگرسیون

# %% 1. Import Libraries
import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# %% 2. Create Dataset
# تعریف داده‌های جدول تمرین
# واحد قیمت: میلیون تومان

data = {
    "Size": [50, 70, 90, 60, 80, 100],
    "Rooms": [2, 3, 4, 2, 3, 4],
    "Age": [5, 10, 15, 7, 12, 20],
    "Price": [1500, 2000, 2500, 1800, 2200, 2700]
}

df = pd.DataFrame(data)

print("\n--- Original Dataset ---")
print(df)

# %% 3. Define Independent and Dependent Variables
# متغیرهای مستقل: متراژ، تعداد اتاق، سن ساختمان
# متغیر وابسته: قیمت خانه

X = df[["Size", "Rooms", "Age"]]
y = df["Price"]

# %% 4. Ordinary Least Squares (OLS)
# اضافه کردن ستون یک برای محاسبه ضریب ثابت

X_matrix = np.column_stack([
    np.ones(len(X)),
    X.to_numpy()
])

# محاسبه ضرایب با روش حداقل مربعات
beta_linear = np.linalg.lstsq(
    X_matrix,
    y.to_numpy(),
    rcond=None
)[0]

print("\n--- OLS Coefficients ---")

for i, beta in enumerate(beta_linear):
    print(f"Beta {i}: {beta:.6f}")

# %% 5. Multiple Linear Regression
# ساخت مدل رگرسیون خطی چندمتغیره

linear_model = LinearRegression()

# آموزش مدل
linear_model.fit(X, y)

print("\n--- Multiple Linear Regression ---")

print(f"Intercept: {linear_model.intercept_:.6f}")

for feature, coef in zip(X.columns, linear_model.coef_):
    print(f"{feature}: {coef:.6f}")

# بررسی تطابق ضرایب با روش OLS
sklearn_beta = np.r_[
    linear_model.intercept_,
    linear_model.coef_
]

print(
    "OLS and sklearn coefficients match:",
    np.allclose(beta_linear, sklearn_beta)
)

# %% 6. Linear Model Prediction
# پیش‌بینی قیمت خانه‌های موجود

y_pred_linear = linear_model.predict(X)

df["Predicted_Linear"] = y_pred_linear

# Residual = Actual - Predicted
df["Residual_Linear"] = y - y_pred_linear

print("\n--- Linear Model Predictions ---")

print(df[[
    "Price",
    "Predicted_Linear",
    "Residual_Linear"
]].round(4))

# %% 7. Evaluate Linear Model

mse_linear = mean_squared_error(y, y_pred_linear)
r2_linear = r2_score(y, y_pred_linear)

print("\n--- Linear Model Evaluation ---")
print(f"MSE: {mse_linear:.6f}")
print(f"R-Squared: {r2_linear:.6f}")

# %% 8. Polynomial Regression
# فقط متراژ به توان دو می‌رسد.
# سایر متغیرها خطی باقی می‌مانند.

df["Size2"] = df["Size"] ** 2

X_poly = df[["Size", "Size2", "Rooms", "Age"]]

# محاسبه ضرایب مدل چندجمله‌ای با OLS

X_poly_matrix = np.column_stack([
    np.ones(len(X_poly)),
    X_poly.to_numpy()
])

beta_poly = np.linalg.lstsq(
    X_poly_matrix,
    y.to_numpy(),
    rcond=None
)[0]

print("\n--- Polynomial OLS Coefficients ---")

for i, beta in enumerate(beta_poly):
    print(f"Beta {i}: {beta:.6f}")

# ساخت و آموزش مدل چندجمله‌ای

poly_model = LinearRegression()
poly_model.fit(X_poly, y)

print("\n--- Polynomial Regression ---")
print(f"Intercept: {poly_model.intercept_:.6f}")

for feature, coef in zip(
    X_poly.columns,
    poly_model.coef_
):
    print(f"{feature}: {coef:.6f}")

# %% 9. Polynomial Model Prediction
# پیش‌بینی قیمت با مدل چندجمله‌ای

y_pred_poly = poly_model.predict(X_poly)

df["Predicted_Poly"] = y_pred_poly
df["Residual_Poly"] = y - y_pred_poly

# %% 10. Evaluate Polynomial Model

mse_poly = mean_squared_error(y, y_pred_poly)
r2_poly = r2_score(y, y_pred_poly)

print("\n--- Polynomial Model Evaluation ---")
print(f"MSE: {mse_poly:.6f}")
print(f"R-Squared: {r2_poly:.6f}")

# %% 11. Compare Both Models
# جدول مقایسه عملکرد مدل‌ها روی داده‌های آموزش

comparison = pd.DataFrame({
    "Model": [
        "Multiple Linear Regression",
        "Polynomial Regression"
    ],
    "MSE": [
        mse_linear,
        mse_poly
    ],
    "R2": [
        r2_linear,
        r2_poly
    ],
    "Parameters": [4, 5]
})

print("\n--- Model Comparison ---")
print(comparison.round(6))

print("\n--- Actual and Predicted Prices ---")

print(df[[
    "Price",
    "Predicted_Linear",
    "Predicted_Poly"
]].round(4))

# %% 12. Predict a New House
# نمونه جدید: خانه 85 متری، 3 اتاق، سن 12 سال

new_house = pd.DataFrame({
    "Size": [85],
    "Rooms": [3],
    "Age": [12]
})

# پیش‌بینی توسط مدل خطی

new_linear_prediction = linear_model.predict(new_house)

# ایجاد ویژگی درجه دوم برای مدل چندجمله‌ای

new_house_poly = new_house.copy()
new_house_poly["Size2"] = new_house_poly["Size"] ** 2

new_house_poly = new_house_poly[[
    "Size",
    "Size2",
    "Rooms",
    "Age"
]]

new_poly_prediction = poly_model.predict(new_house_poly)

print("\n--- New House Price Prediction ---")

print(
    f"Linear Model: "
    f"{new_linear_prediction[0]:.2f} million Tomans"
)

print(
    f"Polynomial Model: "
    f"{new_poly_prediction[0]:.2f} million Tomans"
)
