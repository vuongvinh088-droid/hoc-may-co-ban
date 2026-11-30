import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


def load_and_split_data(csv_path, target_col, test_size=0.2, random_state=42):
    df = pd.read_csv(csv_path)
    X = df.drop(columns=[target_col])
    y = df[target_col]
    return train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )


def build_preprocessor(X):
    numeric_features = X.select_dtypes(
        include=["int64", "float64", "int32", "float32"]
    ).columns.tolist()
    categorical_features = X.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )


def get_model_experiments(preprocessor):
    experiments = {
        "KNN": {
            "pipeline": Pipeline(
                steps=[
                    ("preprocessor", preprocessor),
                    ("model", KNeighborsClassifier()),
                ]
            ),
            "param_grid": {
                "model__n_neighbors": [3, 5, 7, 11],
                "model__weights": ["uniform", "distance"],
                "model__metric": ["euclidean", "manhattan"],
            },
        },
        "DecisionTree": {
            "pipeline": Pipeline(
                steps=[
                    ("preprocessor", preprocessor),
                    ("model", DecisionTreeClassifier(random_state=42)),
                ]
            ),
            "param_grid": {
                "model__max_depth": [None, 5, 10, 15, 20],
                "model__min_samples_split": [2, 5, 10],
                "model__min_samples_leaf": [1, 2, 4],
            },
        },
        "RandomForest": {
            "pipeline": Pipeline(
                steps=[
                    ("preprocessor", preprocessor),
                    ("model", RandomForestClassifier(random_state=42)),
                ]
            ),
            "param_grid": {
                "model__n_estimators": [100, 200],
                "model__max_depth": [None, 10, 20],
                "model__min_samples_split": [2, 5],
                "model__max_features": ["sqrt", "log2"],
            },
        },
    }
    return experiments


def optimize_models(X_train, y_train, preprocessor):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    experiments = get_model_experiments(preprocessor)
    results = {}

    for name, cfg in experiments.items():
        grid = GridSearchCV(
            estimator=cfg["pipeline"],
            param_grid=cfg["param_grid"],
            cv=cv,
            scoring="f1_weighted",
            n_jobs=-1,
            refit=True,
        )
        grid.fit(X_train, y_train)
        results[name] = {
            "grid": grid,
            "best_estimator": grid.best_estimator_,
            "best_params": grid.best_params_,
            "cv_best_score": grid.best_score_,
        }
    return results


def evaluate_and_compare(
    results, X_test, y_test, baseline_model=None, baseline_name="Baseline (Stage 1)"
):
    comparison_rows = []

    if baseline_model is not None:
        y_base_pred = baseline_model.predict(X_test)
        comparison_rows.append(
            {
                "Model": baseline_name,
                "CV_Score": np.nan,
                "Test_Accuracy": accuracy_score(y_test, y_base_pred),
                "Test_F1_Weighted": f1_score(
                    y_test, y_base_pred, average="weighted"
                ),
            }
        )

    best_model_name = None
    best_model_estimator = None
    best_f1 = -1.0

    for name, info in results.items():
        estimator = info["best_estimator"]
        y_pred = estimator.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average="weighted")

        comparison_rows.append(
            {
                "Model": name,
                "CV_Score": info["cv_best_score"],
                "Test_Accuracy": acc,
                "Test_F1_Weighted": f1,
            }
        )

        if f1 > best_f1:
            best_f1 = f1
            best_model_name = name
            best_model_estimator = estimator

    comparison_df = pd.DataFrame(comparison_rows).sort_values(
        by="Test_F1_Weighted", ascending=False
    )
    print(comparison_df.to_string(index=False))
    print("\nBest Model:", best_model_name)
    print("Best Params:", results[best_model_name]["best_params"])
    print("\nClassification Report (Best Model):")
    print(classification_report(y_test, best_model_estimator.predict(X_test)))

    return best_model_name, best_model_estimator, comparison_df


def save_and_verify_model(model, output_path="best_model.pkl", X_sample=None):
    joblib.dump(model, output_path)
    loaded_model = joblib.load(output_path)
    if X_sample is not None:
        _ = loaded_model.predict(X_sample)
    return loaded_model


def main():
    csv_path = "data.csv"
    target_col = "target"
    baseline_model_path = None

    X_train, X_test, y_train, y_test = load_and_split_data(csv_path, target_col)
    preprocessor = build_preprocessor(X_train)

    baseline_model = None
    if baseline_model_path:
        baseline_model = joblib.load(baseline_model_path)

    results = optimize_models(X_train, y_train, preprocessor)
    best_name, best_model, _ = evaluate_and_compare(
        results=results,
        X_test=X_test,
        y_test=y_test,
        baseline_model=baseline_model,
        baseline_name="Baseline Stage 1",
    )
    save_and_verify_model(best_model, output_path="final_model.pkl", X_sample=X_test.head(5))


if __name__ == "__main__":
    main()
