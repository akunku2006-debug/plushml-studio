"""Modul Supervised Learning (Klasifikasi & Regresi) berbasis scikit-learn tanpa data leakage."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor


def _build_preprocessor(
    num_features: List[str],
    cat_features: List[str],
    missing_strategy: str,
    scaling: str,
) -> ColumnTransformer:
    transformers = []

    if num_features:
        num_steps = []
        if missing_strategy == "impute_mean":
            num_steps.append(("imputer", SimpleImputer(strategy="mean")))
        elif missing_strategy == "impute_median":
            num_steps.append(("imputer", SimpleImputer(strategy="median")))
        if scaling == "standard":
            num_steps.append(("scaler", StandardScaler()))
        elif scaling == "minmax":
            num_steps.append(("scaler", MinMaxScaler()))
        if num_steps:
            transformers.append(("num", Pipeline(num_steps), num_features))
        else:
            transformers.append(("num", "passthrough", num_features))

    if cat_features:
        cat_steps = []
        if missing_strategy.startswith("impute"):
            cat_steps.append(("imputer", SimpleImputer(strategy="most_frequent")))
        cat_steps.append(
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
        )
        transformers.append(("cat", Pipeline(cat_steps), cat_features))

    return ColumnTransformer(transformers=transformers, remainder="drop")


def _extract_feature_importance(
    pipeline: Pipeline,
    num_features: List[str],
    cat_features: List[str],
) -> Optional[pd.DataFrame]:
    """Mengambil feature importance atau koefisien absolut dari model jika tersedia."""
    estimator = pipeline.named_steps["model"]
    preprocessor: ColumnTransformer = pipeline.named_steps["prep"]

    try:
        feature_names = list(preprocessor.get_feature_names_out())
        feature_names = [
            f.replace("num__", "").replace("cat__", "") for f in feature_names
        ]
    except Exception:
        feature_names = num_features + cat_features

    values = None
    if hasattr(estimator, "feature_importances_"):
        values = np.asarray(estimator.feature_importances_, dtype=float)
    elif hasattr(estimator, "coef_"):
        coef = np.asarray(estimator.coef_, dtype=float)
        values = np.mean(np.abs(coef), axis=0) if coef.ndim > 1 else np.abs(coef)

    if values is None or len(values) == 0:
        return None

    if len(feature_names) != len(values):
        feature_names = [f"Fitur_{i + 1}" for i in range(len(values))]

    total = float(values.sum())
    norm_vals = values / total if total > 0 else values

    imp_df = pd.DataFrame({"Fitur": feature_names, "Importance": norm_vals})
    imp_df = imp_df.sort_values("Importance", ascending=False).reset_index(drop=True)
    return imp_df


def run_supervised_experiment(
    df: pd.DataFrame,
    target_col: str,
    feature_cols: List[str],
    task_type: str,
    algorithm: str,
    params: Dict[str, Any],
    missing_strategy: str = "impute_mean",
    scaling: str = "standard",
    train_ratio: float = 0.8,
    random_state: int = 42,
    use_stratify: bool = True,
) -> Dict[str, Any]:
    """Menjalankan pipeline training, evaluasi, dan penyusunan tabel prediksi."""
    t0 = time.perf_counter()

    if not target_col:
        raise ValueError("Pilih variabel target terlebih dahulu.")
    if not feature_cols:
        raise ValueError("Pilih minimal 1 variabel fitur.")

    selected_cols = feature_cols + [target_col]
    work_df = df[selected_cols].copy()
    initial_rows = len(work_df)

    # Target tidak boleh kosong
    work_df = work_df.dropna(subset=[target_col])
    if missing_strategy == "drop":
        work_df = work_df.dropna(subset=feature_cols)

    dropped_rows = initial_rows - len(work_df)
    if len(work_df) < 12:
        raise ValueError(
            "Jumlah baris valid terlalu sedikit setelah menghapus nilai kosong (minimal 12 baris)."
        )

    X = work_df[feature_cols].copy()
    y = work_df[target_col].copy()

    if task_type == "classification":
        y = y.astype(str)
        unique_classes = y.nunique()
        if unique_classes < 2:
            raise ValueError("Target klasifikasi harus memiliki minimal 2 kelas berbeda.")
        if unique_classes > 25:
            raise ValueError(
                f"Target memiliki terlalu banyak kelas ({unique_classes}). Pertimbangkan mode Regresi."
            )
    else:
        y = pd.to_numeric(y, errors="coerce")
        bad_mask = y.isna()
        if bad_mask.any():
            X = X.loc[~bad_mask]
            y = y.loc[~bad_mask]
            dropped_rows += int(bad_mask.sum())
        if len(y) < 12:
            raise ValueError("Nilai target numerik valid untuk regresi terlalu sedikit.")

    num_features = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_features = [c for c in feature_cols if c not in num_features]
    for col in cat_features:
        if pd.api.types.is_bool_dtype(X[col]):
            X[col] = X[col].astype(object)

    # Cek kelayakan stratify agar tidak crash pada kelas langka atau test set terlalu kecil
    test_size = round(1.0 - float(train_ratio), 2)
    est_test_n = int(np.ceil(len(y) * test_size))
    stratify_arg = None
    warning_msg = None
    if task_type == "classification" and use_stratify:
        min_count = int(y.value_counts().min())
        n_classes = int(y.nunique())
        if min_count >= 2 and est_test_n >= n_classes and (len(y) - est_test_n) >= n_classes:
            stratify_arg = y
        else:
            warning_msg = (
                "Ada kelas dengan jumlah sampel < 2 atau ukuran data test lebih kecil dari jumlah kelas, "
                "sehingga Stratified Split dinonaktifkan otomatis."
            )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=int(random_state),
        stratify=stratify_arg,
    )

    if len(X_test) < 1 or len(X_train) < 2:
        raise ValueError("Proporsi train/test menghasilkan terlalu sedikit data.")

    # Pilih estimator sesuai kasus & algoritma
    if task_type == "classification":
        if algorithm == "Decision Tree Classifier":
            model = DecisionTreeClassifier(
                max_depth=int(params.get("max_depth", 5)),
                min_samples_split=int(params.get("min_samples_split", 4)),
                random_state=int(random_state),
            )
        elif algorithm == "K-Nearest Neighbors (KNN)":
            k_val = min(int(params.get("n_neighbors", 5)), len(X_train))
            model = KNeighborsClassifier(
                n_neighbors=max(1, k_val),
                metric=str(params.get("metric", "euclidean")),
            )
        elif algorithm == "Logistic Regression":
            model = LogisticRegression(
                C=float(params.get("C", 1.0)),
                max_iter=int(params.get("max_iter", 500)),
                random_state=int(random_state),
            )
        elif algorithm == "Random Forest Classifier":
            model = RandomForestClassifier(
                n_estimators=int(params.get("n_estimators", 100)),
                max_depth=int(params.get("max_depth", 6)),
                random_state=int(random_state),
                n_jobs=1,
            )
        else:
            raise ValueError(f"Algoritma klasifikasi tidak dikenal: {algorithm}")
    else:
        if algorithm == "Linear Regression":
            alpha = float(params.get("alpha", 0.0))
            model = Ridge(alpha=alpha) if alpha > 0 else LinearRegression()
        elif algorithm == "Decision Tree Regressor":
            model = DecisionTreeRegressor(
                max_depth=int(params.get("max_depth", 5)),
                min_samples_split=int(params.get("min_samples_split", 4)),
                random_state=int(random_state),
            )
        elif algorithm == "K-Nearest Neighbors Regressor":
            k_val = min(int(params.get("n_neighbors", 5)), len(X_train))
            model = KNeighborsRegressor(
                n_neighbors=max(1, k_val),
                metric=str(params.get("metric", "euclidean")),
            )
        elif algorithm == "Random Forest Regressor":
            model = RandomForestRegressor(
                n_estimators=int(params.get("n_estimators", 100)),
                max_depth=int(params.get("max_depth", 6)),
                random_state=int(random_state),
                n_jobs=1,
            )
        else:
            raise ValueError(f"Algoritma regresi tidak dikenal: {algorithm}")

    preprocessor = _build_preprocessor(num_features, cat_features, missing_strategy, scaling)
    pipeline = Pipeline([("prep", preprocessor), ("model", model)])
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    # Susun metrik & hasil prediksi
    pred_df = X_test.copy().reset_index(drop=True)
    if task_type == "classification":
        y_true_arr = np.asarray(y_test, dtype=str)
        y_pred_arr = np.asarray(y_pred, dtype=str)
        labels = sorted(list(set(y_true_arr) | set(y_pred_arr)))
        cm = confusion_matrix(y_true_arr, y_pred_arr, labels=labels)
        report_dict = classification_report(
            y_true_arr, y_pred_arr, labels=labels, output_dict=True, zero_division=0
        )
        per_class_rows = [
            {
                "Kelas": lbl,
                "Precision": round(report_dict[lbl]["precision"], 4),
                "Recall": round(report_dict[lbl]["recall"], 4),
                "F1-Score": round(report_dict[lbl]["f1-score"], 4),
                "Support": int(report_dict[lbl]["support"]),
            }
            for lbl in labels
            if lbl in report_dict
        ]
        metrics = {
            "accuracy": float(accuracy_score(y_true_arr, y_pred_arr)),
            "precision_macro": float(precision_score(y_true_arr, y_pred_arr, average="macro", zero_division=0)),
            "recall_macro": float(recall_score(y_true_arr, y_pred_arr, average="macro", zero_division=0)),
            "f1_macro": float(f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=0)),
            "classes": labels,
            "confusion_matrix": cm,
            "per_class_df": pd.DataFrame(per_class_rows),
            "correct_count": int(np.sum(y_true_arr == y_pred_arr)),
            "total_count": int(len(y_true_arr)),
        }
        pred_df["Actual_Target"] = y_true_arr
        pred_df["Predicted_Target"] = y_pred_arr
        pred_df["Status"] = np.where(y_true_arr == y_pred_arr, "Benar", "Salah")
        y_true_out = y_true_arr
        y_pred_out = y_pred_arr
    else:
        y_true_arr = np.asarray(y_test, dtype=float)
        y_pred_arr = np.asarray(y_pred, dtype=float)
        mse = float(mean_squared_error(y_true_arr, y_pred_arr))
        metrics = {
            "r2": float(r2_score(y_true_arr, y_pred_arr)),
            "mae": float(mean_absolute_error(y_true_arr, y_pred_arr)),
            "mse": mse,
            "rmse": float(np.sqrt(mse)),
            "total_count": int(len(y_true_arr)),
        }
        pred_df["Actual_Target"] = np.round(y_true_arr, 4)
        pred_df["Predicted_Target"] = np.round(y_pred_arr, 4)
        pred_df["Residual"] = np.round(y_true_arr - y_pred_arr, 4)
        y_true_out = y_true_arr
        y_pred_out = y_pred_arr

    importance_df = _extract_feature_importance(pipeline, num_features, cat_features)
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

    return {
        "kind": "Supervised",
        "timestamp": time.strftime("%H:%M:%S"),
        "task_type": task_type,
        "algorithm": algorithm,
        "target_col": target_col,
        "feature_cols": feature_cols,
        "params": dict(params),
        "missing_strategy": missing_strategy,
        "scaling": scaling,
        "train_ratio": train_ratio,
        "train_count": int(len(X_train)),
        "test_count": int(len(X_test)),
        "dropped_rows": int(dropped_rows),
        "warning_msg": warning_msg,
        "metrics": metrics,
        "importance_df": importance_df,
        "predictions_df": pred_df,
        "y_test": y_true_out,
        "y_pred": y_pred_out,
        "elapsed_ms": elapsed_ms,
    }
