""" 
تمرین تحلیل آماری داده – آزمون صفحه ۷۲ جزوه
موضوع: رگرسیون خطی چندمتغیره و Polynomial Regression درجه دو
داده‌ها عیناً از جدول آزمون استاد وارد شده‌اند؛ قیمت برحسب میلیون تومان است.
"""

# ============================================================
# بخش ۰: کتابخانه‌ها
# NumPy برای محاسبات عددی، pandas برای داده‌های جدولی،
# Matplotlib برای نمودار و scikit-learn برای مدل‌سازی و ارزیابی.
# ============================================================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# ============================================================
# بخش ۱: داده‌های آزمون صفحه ۷۲
# Price متغیر وابسته؛ Area، Rooms و Age متغیرهای مستقل هستند.
# ============================================================
df = pd.DataFrame({
    "Area": [50, 70, 90, 60, 80, 100],
    "Rooms": [2, 3, 4, 2, 3, 4],
    "Age": [5, 10, 15, 7, 12, 20],
    "Price": [1500, 2000, 2500, 1800, 2200, 2700]
})
print("\nداده‌های آزمون:")
print(df.to_string(index=False))

# ============================================================
# بخش ۲: تعریف X و Y و فرم ماتریسی
# مدل به فرم Y = Xβ + ε نوشته می‌شود. ستون اول ماتریس طراحی
# شامل ۱هاست تا عرض از مبدأ (β0) نیز تخمین زده شود.
# ============================================================
feature_names = ["Area", "Rooms", "Age"]
X = df[feature_names]
y = df["Price"]
X_matrix = np.column_stack([np.ones(len(df)), X.to_numpy()])
Y_vector = y.to_numpy().reshape(-1, 1)
print("\nماتریس X:")
print(X_matrix)
print("\nبردار Y:")
print(Y_vector)

# ============================================================
# بخش ۳: تخمین OLS به روش ماتریسی
# فرمول جزوه: β_hat = (XᵀX)^(-1)XᵀY.
# برای پایداری عددی، np.linalg.lstsq مسئله کمترین مربعات را
# مستقیماً حل می‌کند و نیازی به محاسبه صریح معکوس نیست.
# ============================================================
beta_ols, *_ = np.linalg.lstsq(X_matrix, Y_vector, rcond=None)
print("\nضرایب OLS با NumPy (β0 تا β3):")
print(beta_ols.ravel())

# ============================================================
# بخش ۴: Multiple Linear Regression
# Price = β0 + β1 Area + β2 Rooms + β3 Age + ε
# fit ضرایب را با روش کمترین مربعات تخمین می‌زند.
# ============================================================
linear_model = LinearRegression()
linear_model.fit(X, y)
print("\nمدل رگرسیون خطی چندمتغیره:")
print("Intercept:", linear_model.intercept_)
for name, coef in zip(feature_names, linear_model.coef_):
    print(f"{name}: {coef:.6f}")
print(
    f"Price = {linear_model.intercept_:.6f}"
    f" + {linear_model.coef_[0]:.6f}*Area"
    f" + {linear_model.coef_[1]:.6f}*Rooms"
    f" + {linear_model.coef_[2]:.6f}*Age"
)

# ============================================================
# بخش ۵: پیش‌بینی و Residual
# Residual_i = Y_i - Ŷ_i. باقیمانده مثبت یعنی مدل کمتر
# از مقدار واقعی و باقیمانده منفی یعنی بیشتر پیش‌بینی کرده است.
# ============================================================
linear_pred = linear_model.predict(X)
linear_residual = y.to_numpy() - linear_pred
linear_result = df.copy()
linear_result["Predicted_Price"] = linear_pred
linear_result["Residual"] = linear_residual
print("\nنتایج مدل خطی:")
print(linear_result.round(4).to_string(index=False))

# ============================================================
# بخش ۶: معیارهای ارزیابی مدل خطی
# MSE میانگین مربع خطاها، RMSE ریشه MSE، MAE میانگین
# قدر مطلق خطاها و R² سهم تغییرات توضیح‌داده‌شده است.
# معیارها روی همین داده‌های برازش محاسبه می‌شوند.
# ============================================================
linear_mse = mean_squared_error(y, linear_pred)
linear_rmse = np.sqrt(linear_mse)
linear_mae = mean_absolute_error(y, linear_pred)
linear_r2 = r2_score(y, linear_pred)
print("\nمعیارهای مدل خطی:")
print(f"MSE={linear_mse:.6f}")
print(f"RMSE={linear_rmse:.6f} میلیون تومان")
print(f"MAE={linear_mae:.6f} میلیون تومان")
print(f"R²={linear_r2:.8f}")

# ============================================================
# بخش ۷: نمودارهای تشخیصی مدل خطی
# Actual vs Predicted نزدیکی پیش‌بینی‌ها به خط برابری را
# نشان می‌دهد؛ نمودار Residual الگوهای باقیمانده را نمایش می‌دهد.
# با ۶ مشاهده، تفسیر این نمودارها بسیار محدود است.
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].scatter(y, linear_pred)
lo, hi = min(y.min(), linear_pred.min()), max(y.max(), linear_pred.max())
axes[0].plot([lo, hi], [lo, hi], "--")
axes[0].set(title="Actual vs Predicted - Linear", xlabel="Actual Price", ylabel="Predicted Price")
axes[0].grid(alpha=0.3)
axes[1].scatter(linear_pred, linear_residual)
axes[1].axhline(0, linestyle="--")
axes[1].set(title="Residual Plot - Linear", xlabel="Predicted Price", ylabel="Residual")
axes[1].grid(alpha=0.3)
plt.tight_layout()
plt.show()

# ============================================================
# بخش ۸: ایجاد جمله درجه دوم فقط برای متراژ
# مطابق آزمون: Price = β0 + β1 Area + β2 Area²
# + β3 Rooms + β4 Age + ε.
# Rooms و Age بدون تغییر و به‌صورت خطی باقی می‌مانند.
# ============================================================
X_poly = df[["Area", "Rooms", "Age"]].copy()
X_poly["Area_squared"] = X_poly["Area"] ** 2
X_poly = X_poly[["Area", "Area_squared", "Rooms", "Age"]]
print("\nویژگی‌های مدل چندجمله‌ای:")
print(X_poly.to_string(index=False))

# ============================================================
# بخش ۹: آموزش Polynomial Regression درجه دو
# مدل نسبت به Area غیرخطی است، اما نسبت به ضرایب β خطی
# باقی می‌ماند؛ پس تخمین OLS با LinearRegression ممکن است.
# از PolynomialFeatures عمومی استفاده نشده تا توان‌های
# Rooms و Age یا تعامل‌های ناخواسته تولید نشود.
# ============================================================
poly_model = LinearRegression()
poly_model.fit(X_poly, y)
print("\nضرایب مدل Polynomial:")
print("Intercept:", poly_model.intercept_)
for name, coef in zip(X_poly.columns, poly_model.coef_):
    print(f"{name}: {coef:.12f}")

# ============================================================
# بخش ۱۰: پیش‌بینی و ارزیابی مدل Polynomial
# ============================================================
poly_pred = poly_model.predict(X_poly)
poly_residual = y.to_numpy() - poly_pred
poly_result = df.copy()
poly_result["Predicted_Price"] = poly_pred
poly_result["Residual"] = poly_residual
poly_mse = mean_squared_error(y, poly_pred)
poly_rmse = np.sqrt(poly_mse)
poly_mae = mean_absolute_error(y, poly_pred)
poly_r2 = r2_score(y, poly_pred)
print("\nنتایج مدل Polynomial:")
print(poly_result.round(4).to_string(index=False))
print(f"MSE={poly_mse:.6f}, RMSE={poly_rmse:.6f}, MAE={poly_mae:.6f}, R²={poly_r2:.8f}")

# ============================================================
# بخش ۱۱: مقایسه دو مدل
# این مقایسه برازش درون‌نمونه‌ای است، نه ارزیابی مستقل
# روی داده‌های جدید؛ حجم نمونه برای جداسازی معتبر کافی نیست.
# ============================================================
comparison = pd.DataFrame({
    "Model": ["Multiple Linear Regression", "Polynomial Regression (Area²)"],
    "MSE": [linear_mse, poly_mse],
    "RMSE": [linear_rmse, poly_rmse],
    "MAE": [linear_mae, poly_mae],
    "R2": [linear_r2, poly_r2]
})
print("\nمقایسه مدل‌ها:")
print(comparison.round(8).to_string(index=False))

# ============================================================
# بخش ۱۲: پیش‌بینی نمونه تکمیلی
# یک خانه فرضی با متراژ ۷۵، سه اتاق و سن ۱۰ سال.
# این مثال تکمیلی است و جزو خواسته صریح آزمون نیست.
# ============================================================
new_house = pd.DataFrame({"Area": [75], "Rooms": [3], "Age": [10]})
pred_new_linear = linear_model.predict(new_house)[0]
new_poly = new_house.copy()
new_poly["Area_squared"] = new_poly["Area"] ** 2
new_poly = new_poly[["Area", "Area_squared", "Rooms", "Age"]]
pred_new_poly = poly_model.predict(new_poly)[0]
print("\nپیش‌بینی خانه فرضی (میلیون تومان):")
print("Linear:", pred_new_linear)
print("Polynomial:", pred_new_poly)

# ============================================================
# بخش ۱۳: جمع‌بندی و محدودیت‌ها
# تنها ۶ مشاهده وجود دارد. مدل خطی ۴ پارامتر و مدل درجه
# دو ۵ پارامتر دارد؛ بنابراین درجات آزادی باقیمانده کم است.
# ضریب Area² نزدیک صفر است و این نمونه شاهدی بر غیرخطی بودن
# رابطه ارائه نمی‌کند. داده بیشتر و اعتبارسنجی لازم است.
# ============================================================
print("\nدرجه آزادی باقیمانده مدل خطی:", len(df) - 4)
print("درجه آزادی باقیمانده مدل Polynomial:", len(df) - 5)
print("ضریب Area²:", poly_model.coef_[1])
print("با این داده کوچک، افزودن جمله درجه دوم بهبود محسوسی ندارد.")
