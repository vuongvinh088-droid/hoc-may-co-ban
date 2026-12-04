import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier

# 1. Tải tập dữ liệu 'digits'
digits = load_digits()
X, y = digits.data, digits.target

# 2. Khởi tạo mô hình Decision Tree
model = DecisionTreeClassifier(random_state=42)

# 3. Đánh giá bằng 5-fold cross-validation
scores = cross_val_score(model, X, y, cv=5, scoring="accuracy")

# 4. In kết quả từng fold và giá trị trung bình
print("Accuracy từng fold (k=5):", scores)
print("Accuracy trung bình:", np.mean(scores))