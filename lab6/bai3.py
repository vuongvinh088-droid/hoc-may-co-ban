from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier

# 1. Tải tập dữ liệu 'breast_cancer'
data = load_breast_cancer()
X, y = data.data, data.target

# 2. Khởi tạo mô hình KNN
knn = KNeighborsClassifier()

# 3. Cấu hình param_grid
param_grid = {
    "n_neighbors": list(range(1, 21)),
    "weights": ["uniform", "distance"],
}

# 4. Tìm bộ tham số tốt nhất với GridSearchCV (k=5)
grid_search = GridSearchCV(
    estimator=knn, param_grid=param_grid, cv=5, scoring="accuracy"
)
grid_search.fit(X, y)

# 5. In kết quả tốt nhất
print("Bộ tham số tốt nhất (best_params_):", grid_search.best_params_)
print("Độ chính xác CV cao nhất (best_score_):", grid_search.best_score_)