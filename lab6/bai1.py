import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

# 1. Tạo tập dữ liệu giả (hàm sin có nhiễu)
np.random.seed(42)
n_samples = 40
X = np.sort(np.random.uniform(0, 2 * np.pi, n_samples))
y_true = np.sin(X)
y = y_true + np.random.normal(0, 0.25, n_samples)

X_reshape = X[:, np.newaxis]
X_grid = np.linspace(0, 2 * np.pi, 300)[:, np.newaxis]

# 2. Huấn luyện 3 mô hình với bậc đa thức khác nhau
degrees = [1, 3, 15]
labels = [
    "Bậc 1 (Underfitting - Bias cao)",
    "Bậc 3 (Good fit)",
    "Bậc 15 (Overfitting - Variance cao)",
]
colors = ["red", "green", "purple"]

# 3. Vẽ biểu đồ so sánh
plt.figure(figsize=(10, 6))
plt.scatter(
    X, y, color="black", alpha=0.7, label="Dữ liệu có nhiễu (Observed data)"
)
plt.plot(
    X_grid,
    np.sin(X_grid),
    color="blue",
    linestyle="--",
    linewidth=2,
    label="Hàm thực tế sin(x)",
)

for deg, label, color in zip(degrees, labels, colors):
  model = make_pipeline(PolynomialFeatures(degree=deg), LinearRegression())
  model.fit(X_reshape, y)
  y_pred = model.predict(X_grid)
  plt.plot(X_grid, y_pred, color=color, linewidth=2, label=label)

plt.ylim(-1.8, 1.8)
plt.title("So sánh Underfitting, Good Fit và Overfitting với Polynomial Regression")
plt.xlabel("X")
plt.ylabel("y")
plt.legend()
plt.grid(True, linestyle=":", alpha=0.6)
plt.show()