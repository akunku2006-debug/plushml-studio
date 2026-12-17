"""Modul Unsupervised Learning (K-Means + Advanced Clustering: DBSCAN, Agglomerative, GMM)."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from src.config import MAX_HIERARCHICAL_ROWS


def prepare_numeric_matrix(
    df: pd.DataFrame,
    feature_cols: List[str],
    missing_strategy: str = "impute_mean",
    scaling: str = "standard",
) -> Tuple[np.ndarray, pd.DataFrame, int]:
    """Menyiapkan matriks fitur numerik untuk clustering."""
    if len(feature_cols) < 2:
        raise ValueError("Pilih minimal 2 fitur numerik untuk analisis clustering.")

    sub = df[feature_cols].copy()
    for col in feature_cols:
        sub[col] = pd.to_numeric(sub[col], errors="coerce")

    initial_rows = len(sub)
    valid_mask = ~sub.isna().any(axis=1) if missing_strategy == "drop" else ~sub.isna().all(axis=1)
    dropped = int(initial_rows - valid_mask.sum())
    kept_idx = df.index[valid_mask]
    raw_kept_df = df.loc[kept_idx].reset_index(drop=True)
    X_df = sub.loc[valid_mask].reset_index(drop=True)

    if len(X_df) < 5:
        raise ValueError("Observasi valid terlalu sedikit untuk clustering (minimal 5 baris).")

    X_vals = X_df.to_numpy(dtype=float)
    if missing_strategy.startswith("impute"):
        strat = "median" if missing_strategy == "impute_median" else "mean"
        imputer = SimpleImputer(strategy=strat)
        X_vals = imputer.fit_transform(X_vals)

    if scaling == "standard":
        X_scaled = StandardScaler().fit_transform(X_vals)
    elif scaling == "minmax":
        X_scaled = MinMaxScaler().fit_transform(X_vals)
    else:
        X_scaled = X_vals.copy()

    return X_scaled, raw_kept_df, dropped


def compute_k_distance_and_suggested_eps(
    X_scaled: np.ndarray,
    min_samples: int = 5,
    metric: str = "euclidean",
) -> Tuple[np.ndarray, float]:
    """Menghitung kurva k-distance dan saran eps heuristik untuk DBSCAN."""
    k = max(2, min(int(min_samples), len(X_scaled) - 1))
    nn = NearestNeighbors(n_neighbors=k, metric=metric)
    nn.fit(X_scaled)
    dists, _ = nn.kneighbors(X_scaled)
    k_dists = np.sort(dists[:, -1])
    # Persentil ke-85 sebagai estimasi praktis sebelum lonjakan noise
    idx = min(len(k_dists) - 1, int(len(k_dists) * 0.85))
    eps_guess = max(0.05, float(np.round(k_dists[idx], 3)))
    return k_dists, eps_guess


def compute_elbow_curve(
    X_scaled: np.ndarray,
    k_max: int = 9,
    random_state: int = 42,
) -> pd.DataFrame:
    """Menghitung Inertia (WCSS) untuk K = 2..k_max."""
    upper = min(int(k_max), len(X_scaled) - 1)
    ks = list(range(2, max(3, upper + 1)))
    inertias = []
    for k in ks:
        km = KMeans(n_clusters=k, n_init="auto", random_state=int(random_state), max_iter=100)
        km.fit(X_scaled)
        inertias.append(float(km.inertia_))
    return pd.DataFrame({"K": ks, "Inertia": inertias})


def _compute_internal_metrics(
    X_scaled: np.ndarray,
    labels: np.ndarray,
    random_state: int,
) -> Dict[str, Any]:
    """Menghitung Silhouette, Davies-Bouldin, dan Calinski-Harabasz (mengabaikan noise -1)."""
    valid_mask = labels >= 0
    X_valid = X_scaled[valid_mask]
    y_valid = labels[valid_mask]
    unique_clusters = np.unique(y_valid)
    n_clusters = int(len(unique_clusters))

    if n_clusters < 2 or len(y_valid) <= n_clusters:
        return {
            "silhouette": None,
            "davies_bouldin": None,
            "calinski_harabasz": None,
            "valid_clusters": n_clusters,
            "sampled_silhouette": False,
        }

    sampled = len(y_valid) > 1500
    sil = float(
        silhouette_score(
            X_valid,
            y_valid,
            sample_size=1000 if sampled else None,
            random_state=int(random_state) if sampled else None,
        )
    )
    dbi = float(davies_bouldin_score(X_valid, y_valid))
    ch = float(calinski_harabasz_score(X_valid, y_valid))

    return {
        "silhouette": sil,
        "davies_bouldin": dbi,
        "calinski_harabasz": ch,
        "valid_clusters": n_clusters,
        "sampled_silhouette": sampled,
    }


def run_unsupervised_experiment(
    df: pd.DataFrame,
    feature_cols: List[str],
    algorithm: str,
    params: Dict[str, Any],
    missing_strategy: str = "impute_mean",
    scaling: str = "standard",
    random_state: int = 42,
) -> Dict[str, Any]:
    """Menjalankan algoritma clustering, PCA 2D, profil centroid, dan metrik evaluasi."""
    t0 = time.perf_counter()
    X_scaled, raw_kept_df, dropped = prepare_numeric_matrix(
        df, feature_cols, missing_strategy, scaling
    )

    extra_metrics: Dict[str, Any] = {}
    probabilities = None
    elbow_df = None
    k_dists = None

    if algorithm == "K-Means Clustering":
        n_clusters = min(int(params.get("n_clusters", 3)), len(X_scaled) - 1)
        model = KMeans(
            n_clusters=max(2, n_clusters),
            init=str(params.get("init", "k-means++")),
            max_iter=int(params.get("max_iter", 200)),
            n_init="auto",
            random_state=int(random_state),
        )
        labels = model.fit_predict(X_scaled)
        extra_metrics["Inertia (WCSS)"] = float(model.inertia_)
        extra_metrics["Iterasi"] = int(model.n_iter_)
        elbow_df = compute_elbow_curve(X_scaled, k_max=9, random_state=random_state)

    elif algorithm == "DBSCAN (Advanced)":
        eps = float(params.get("eps", 0.6))
        min_samples = int(params.get("min_samples", 5))
        metric = str(params.get("metric", "euclidean"))
        model = DBSCAN(eps=eps, min_samples=min_samples, metric=metric)
        labels = model.fit_predict(X_scaled)
        noise_count = int(np.sum(labels == -1))
        extra_metrics["Noise / Outlier"] = noise_count
        extra_metrics["Noise (%)"] = round(noise_count / len(labels) * 100, 2)
        k_dists, _ = compute_k_distance_and_suggested_eps(X_scaled, min_samples, metric)

    elif algorithm == "Agglomerative Hierarchical (Advanced)":
        if len(X_scaled) > MAX_HIERARCHICAL_ROWS:
            raise ValueError(
                f"Agglomerative Hierarchical dibatasi maksimal {MAX_HIERARCHICAL_ROWS:,} baris "
                "agar penggunaan RAM tetap aman pada hosting gratis. Gunakan K-Means, DBSCAN, atau GMM."
            )
        n_clusters = min(int(params.get("n_clusters", 3)), len(X_scaled) - 1)
        linkage = str(params.get("linkage", "ward"))
        model = AgglomerativeClustering(
            n_clusters=max(2, n_clusters),
            linkage=linkage,
            metric="euclidean",
        )
        labels = model.fit_predict(X_scaled)
        extra_metrics["Linkage"] = linkage

    elif algorithm == "Gaussian Mixture Model / GMM (Advanced)":
        n_components = min(int(params.get("n_components", 3)), len(X_scaled) - 1)
        cov_type = str(params.get("covariance_type", "full"))
        model = GaussianMixture(
            n_components=max(2, n_components),
            covariance_type=cov_type,
            max_iter=int(params.get("max_iter", 150)),
            reg_covar=1e-4,
            random_state=int(random_state),
        )
        labels = model.fit_predict(X_scaled)
        probs = model.predict_proba(X_scaled)
        probabilities = np.max(probs, axis=1)
        extra_metrics["BIC"] = float(model.bic(X_scaled))
        extra_metrics["AIC"] = float(model.aic(X_scaled))
        extra_metrics["Log-Likelihood"] = float(model.score(X_scaled) * len(X_scaled))

    else:
        raise ValueError(f"Algoritma clustering tidak dikenal: {algorithm}")

    labels = np.asarray(labels, dtype=int)
    internal_metrics = _compute_internal_metrics(X_scaled, labels, random_state)

    # PCA 2D projection untuk visualisasi
    pca = PCA(n_components=2, random_state=int(random_state))
    coords_2d = pca.fit_transform(X_scaled)
    explained_ratio = pca.explained_variance_ratio_

    # Susun DataFrame hasil keanggotaan cluster
    result_df = raw_kept_df.copy()
    label_names = np.where(labels == -1, "Noise (-1)", [f"Cluster_{c}" for c in labels])
    result_df["Cluster_ID"] = labels
    result_df["Cluster_Label"] = label_names
    if probabilities is not None:
        result_df["Cluster_Probability"] = np.round(probabilities, 4)

    # Buat profil centroid (rata-rata fitur asli)
    numeric_eval = raw_kept_df[feature_cols].apply(pd.to_numeric, errors="coerce")
    numeric_eval["Cluster_ID"] = labels
    profile_rows = []
    for cid in sorted(np.unique(labels)):
        mask = labels == cid
        cnt = int(np.sum(mask))
        row_info: Dict[str, Any] = {
            "Cluster_ID": int(cid),
            "Label": "Noise (-1)" if cid == -1 else f"Cluster {cid}",
            "Jumlah Anggota": cnt,
            "Proporsi (%)": round(cnt / len(labels) * 100, 2),
        }
        for col in feature_cols:
            row_info[f"Mean {col}"] = round(float(numeric_eval.loc[mask, col].mean()), 3)
        profile_rows.append(row_info)

    profile_df = pd.DataFrame(profile_rows)

    # Data khusus scatter 2D
    plot_df = numeric_eval[feature_cols].copy()
    plot_df["PC1"] = coords_2d[:, 0]
    plot_df["PC2"] = coords_2d[:, 1]
    plot_df["Cluster_ID"] = labels
    plot_df["Cluster_Label"] = np.where(
        labels == -1, "Noise (-1)", [f"Cluster {c}" for c in labels]
    )

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

    return {
        "kind": "Unsupervised",
        "timestamp": time.strftime("%H:%M:%S"),
        "algorithm": algorithm,
        "feature_cols": feature_cols,
        "params": dict(params),
        "missing_strategy": missing_strategy,
        "scaling": scaling,
        "row_count": int(len(labels)),
        "dropped_rows": int(dropped),
        "metrics": internal_metrics,
        "extra_metrics": extra_metrics,
        "explained_ratio": (float(explained_ratio[0]), float(explained_ratio[1])),
        "assignments_df": result_df,
        "profile_df": profile_df,
        "plot_df": plot_df,
        "elbow_df": elbow_df,
        "k_dists": k_dists,
        "elapsed_ms": elapsed_ms,
    }
