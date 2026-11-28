import matplotlib.pyplot as plt
from sklearn.datasets import load_iris, make_blobs
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.cluster import KMeans
from sklearn.tree import DecisionTreeClassifier

iris = load_iris()
X_iris, y_iris = iris.data, iris.target

X_train, X_test, y_train, y_test = train_test_split(
    X_iris, y_iris, test_size=0.3, random_state=42, stratify=y_iris
)

knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)
y_pred_knn = knn.predict(X_test)
knn_acc = accuracy_score(y_test, y_pred_knn)
print(f"=== BÀI 1: KNN (k=5) ===")
print(f"Accuracy trên tập kiểm tra: {knn_acc:.4f}\n")

X_blobs, _ = make_blobs(n_samples=300, centers=3, cluster_std=0.8, random_state=42)
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
clusters = kmeans.fit_predict(X_blobs)
centroids = kmeans.cluster_centers_

plt.figure(figsize=(8, 5))
plt.scatter(X_blobs[:, 0], X_blobs[:, 1], c=clusters, cmap="viridis", s=40, alpha=0.8, label="Dữ liệu")
plt.scatter(
    centroids[:, 0],
    centroids[:, 1],
    c="red",
    marker="X",
    s=200,
    edgecolors="black",
    linewidths=1.2,
    label="Tâm cụm (Centroids)",
)
plt.title("Bài 2: Gom cụm với K-Means (3 cụm)")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.4)
plt.tight_layout()
plt.show()

dt = DecisionTreeClassifier(random_state=42)
dt.fit(X_train, y_train)
y_pred_dt = dt.predict(X_test)
dt_acc = accuracy_score(y_test, y_pred_dt)

print("=== BÀI 3: DECISION TREE ===")
print(f"Accuracy Decision Tree: {dt_acc:.4f} | Accuracy KNN (Bài 1): {knn_acc:.4f}")
if dt_acc > knn_acc:
    print("-> Decision Tree có độ chính xác cao hơn KNN trên tập kiểm tra này.")
elif dt_acc < knn_acc:
    print("-> KNN có độ chính xác cao hơn Decision Tree trên tập kiểm tra này.")
else:
    print("-> Hai mô hình có độ chính xác tương đương nhau trên tập kiểm tra này.")

print("\nClassification Report (Decision Tree):")
print(classification_report(y_test, y_pred_dt, target_names=iris.target_names))

def evaluate_models(X_train, X_test, y_train, y_test):
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
    }
    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        results[name] = accuracy_score(y_test, preds)
    return results

print("=== BÀI 4: ĐÁNH GIÁ ĐỒNG THỜI CÁC MÔ HÌNH ===")
scores = evaluate_models(X_train, X_test, y_train, y_test)
for model_name, score in scores.items():
    print(f"{model_name}: {score:.4f}")
best_model = max(scores, key=scores.get)
print(f"-> Mô hình tốt nhất: {best_model} (Accuracy = {scores[best_model]:.4f})")