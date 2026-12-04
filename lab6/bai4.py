from sklearn.datasets import load_wine
from sklearn.metrics import classification_report
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# 1. Tải dữ liệu 'wine'
wine = load_wine()
X, y = wine.data, wine.target

# 2. Chia dữ liệu thành Train và Test set
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Chuẩn hóa dữ liệu với StandardScaler (fit trên Train, transform cho cả Train và Test để tránh data leakage)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 4. Sử dụng mô hình SVC và GridSearchCV trên tập Train
param_grid = {
    "C": [0.1, 1, 10, 100],
    "kernel": ["linear", "rbf", "poly"],
    "gamma": ["scale", "auto"],
}

grid_search = GridSearchCV(
    estimator=SVC(random_state=42),
    param_grid=param_grid,
    cv=5,
    scoring="accuracy",
)

# 5 & 6. Tìm tham số tối ưu và tự động huấn luyện lại mô hình tốt nhất trên toàn bộ tập Train
grid_search.fit(X_train_scaled, y_train)

print("Tham số tối ưu:", grid_search.best_params_)
print("Điểm CV tốt nhất trên Train:", grid_search.best_score_)

# 7. Dự đoán trên tập Test và in classification_report
best_model = grid_search.best_estimator_
y_pred = best_model.predict(X_test_scaled)

print("\nClassification Report trên tập Test:")
print(classification_report(y_test, y_pred, target_names=wine.target_names))