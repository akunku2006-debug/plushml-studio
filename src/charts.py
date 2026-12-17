"""Visualisasi Plotly interaktif bergaya SigmaPlan (felt pastel & cream)."""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.config import NOISE_COLOR, Sigma_PALETTE


def _apply_Sigma_layout(fig: go.Figure, title: str, height: int = 380) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(family="Fredoka, Nunito, sans-serif", size=16, color="#354756")),
        paper_bgcolor="#fffdf7",
        plot_bgcolor="#fffdf7",
        font=dict(family="Nunito, sans-serif", color="#3b4a56", size=12),
        height=height,
        margin=dict(l=46, r=24, t=54, b=46),
        legend=dict(
            bgcolor="rgba(255,253,247,0.85)",
            bordercolor="#d3c8b2",
            borderwidth=1,
        ),
    )
    fig.update_xaxes(showgrid=True, gridcolor="#e7decb", gridwidth=1, zeroline=False, linecolor="#c7bba2")
    fig.update_yaxes(showgrid=True, gridcolor="#e7decb", gridwidth=1, zeroline=False, linecolor="#c7bba2")
    return fig


def make_confusion_matrix_fig(cm: np.ndarray, classes: List[str]) -> go.Figure:
    fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=classes,
            y=classes,
            text=cm,
            texttemplate="%{text}",
            textfont=dict(size=14, family="Fredoka, Nunito, sans-serif"),
            colorscale=[
                [0.0, "#fbf7ec"],
                [0.35, "#cfe8fb"],
                [0.7, "#9ed46e"],
                [1.0, "#5ea12e"],
            ],
            showscale=True,
            hovertemplate="Aktual: %{y}<br>Prediksi: %{x}<br>Jumlah: %{z}<extra></extra>",
        )
    )
    fig = _apply_Sigma_layout(fig, "Confusion Matrix (Data Testing)", height=360)
    fig.update_xaxes(title="Kelas Prediksi", showgrid=False)
    fig.update_yaxes(title="Kelas Aktual", autorange="reversed", showgrid=False)
    return fig


def make_class_comparison_fig(y_true: np.ndarray, y_pred: np.ndarray, classes: List[str]) -> go.Figure:
    actual_counts = [int(np.sum(y_true == c)) for c in classes]
    pred_counts = [int(np.sum(y_pred == c)) for c in classes]

    fig = go.Figure()
    fig.add_bar(name="Aktual", x=classes, y=actual_counts, marker_color="#61a8df")
    fig.add_bar(name="Prediksi", x=classes, y=pred_counts, marker_color="#7ebd46")
    fig.update_layout(barmode="group")
    fig = _apply_Sigma_layout(fig, "Distribusi Kelas Aktual vs Prediksi", height=360)
    fig.update_xaxes(title="Kelas")
    fig.update_yaxes(title="Jumlah Observasi")
    return fig


def make_actual_vs_predicted_fig(y_true: np.ndarray, y_pred: np.ndarray) -> go.Figure:
    lo = float(min(np.min(y_true), np.min(y_pred)))
    hi = float(max(np.max(y_true), np.max(y_pred)))

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=y_true,
            y=y_pred,
            mode="markers",
            name="Prediksi",
            marker=dict(color="#5da8e0", size=8, opacity=0.85, line=dict(color="white", width=1)),
            hovertemplate="Aktual: %{x:.3f}<br>Prediksi: %{y:.3f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[lo, hi],
            y=[lo, hi],
            mode="lines",
            name="Ideal (y = x)",
            line=dict(color="#e56d6d", width=2.2, dash="dash"),
        )
    )
    fig = _apply_Sigma_layout(fig, "Nilai Aktual vs Prediksi", height=360)
    fig.update_xaxes(title="Aktual")
    fig.update_yaxes(title="Prediksi")
    return fig


def make_residual_fig(y_true: np.ndarray, y_pred: np.ndarray, rmse: float) -> go.Figure:
    residuals = y_true - y_pred
    colors = ["#ef7e7e" if abs(r) > rmse else "#7ebd46" for r in residuals]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=y_pred,
            y=residuals,
            mode="markers",
            name="Residual",
            marker=dict(color=colors, size=8, opacity=0.85, line=dict(color="white", width=1)),
            hovertemplate="Prediksi: %{x:.3f}<br>Residual: %{y:.3f}<extra></extra>",
        )
    )
    fig.add_hline(y=0, line_dash="dash", line_color="#e56d6d", line_width=2)
    fig = _apply_Sigma_layout(fig, "Plot Residual (Aktual − Prediksi)", height=360)
    fig.update_xaxes(title="Nilai Prediksi")
    fig.update_yaxes(title="Residual")
    return fig


def make_feature_importance_fig(importance_df: pd.DataFrame, top_n: int = 12) -> go.Figure:
    sub = importance_df.head(top_n).iloc[::-1]
    colors = [Sigma_PALETTE[i % len(Sigma_PALETTE)] for i in range(len(sub))]
    fig = go.Figure(
        go.Bar(
            x=sub["Importance"] * 100,
            y=sub["Fitur"],
            orientation="h",
            marker_color=colors,
            hovertemplate="%{y}: %{x:.2f}%<extra></extra>",
        )
    )
    fig = _apply_Sigma_layout(fig, f"Top {len(sub)} Kontribusi / Importance Fitur (%)", height=350)
    fig.update_xaxes(title="Kontribusi Relatif (%)")
    return fig


def make_cluster_scatter_fig(
    plot_df: pd.DataFrame,
    x_col: str,
    y_col: str,
    x_label: Optional[str] = None,
    y_label: Optional[str] = None,
) -> go.Figure:
    unique_ids = sorted(plot_df["Cluster_ID"].unique())
    fig = go.Figure()

    for cid in unique_ids:
        sub = plot_df[plot_df["Cluster_ID"] == cid]
        is_noise = cid == -1
        color = NOISE_COLOR if is_noise else Sigma_PALETTE[int(cid) % len(Sigma_PALETTE)]
        label = "Noise (-1)" if is_noise else f"Cluster {cid}"

        fig.add_trace(
            go.Scatter(
                x=sub[x_col],
                y=sub[y_col],
                mode="markers",
                name=label,
                marker=dict(
                    color=color,
                    size=8 if not is_noise else 9,
                    symbol="x" if is_noise else "circle",
                    line=dict(color="white", width=0.9) if not is_noise else None,
                    opacity=0.88,
                ),
                hovertemplate=(
                    f"<b>{label}</b><br>"
                    f"{x_label or x_col}: %{{x:.2f}}<br>"
                    f"{y_label or y_col}: %{{y:.2f}}<extra></extra>"
                ),
            )
        )

        # Tambah marker centroid untuk cluster valid
        if not is_noise and len(sub) > 0:
            fig.add_trace(
                go.Scatter(
                    x=[float(sub[x_col].mean())],
                    y=[float(sub[y_col].mean())],
                    mode="markers",
                    name=f"Centroid {cid}",
                    showlegend=False,
                    marker=dict(
                        color=color,
                        size=14,
                        symbol="diamond",
                        line=dict(color="#2e3f4f", width=2),
                    ),
                    hovertemplate=f"<b>Centroid {cid}</b><br>({x_label or x_col}: %{{x:.2f}}, {y_label or y_col}: %{{y:.2f}})<extra></extra>",
                )
            )

    fig = _apply_Sigma_layout(fig, f"Visualisasi Cluster ({x_label or x_col} vs {y_label or y_col})", height=400)
    fig.update_xaxes(title=x_label or x_col)
    fig.update_yaxes(title=y_label or y_col)
    return fig


def make_cluster_size_fig(profile_df: pd.DataFrame) -> go.Figure:
    colors = [
        NOISE_COLOR if cid == -1 else Sigma_PALETTE[int(cid) % len(Sigma_PALETTE)]
        for cid in profile_df["Cluster_ID"]
    ]
    fig = go.Figure(
        go.Bar(
            x=profile_df["Label"],
            y=profile_df["Jumlah Anggota"],
            marker_color=colors,
            text=profile_df["Jumlah Anggota"],
            textposition="outside",
            hovertemplate="%{x}: %{y} data<extra></extra>",
        )
    )
    fig = _apply_Sigma_layout(fig, "Distribusi Ukuran Anggota per Cluster", height=400)
    fig.update_xaxes(title="Cluster")
    fig.update_yaxes(title="Jumlah Observasi")
    return fig


def make_elbow_fig(elbow_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure(
        go.Scatter(
            x=elbow_df["K"],
            y=elbow_df["Inertia"],
            mode="lines+markers",
            line=dict(color="#5da8e0", width=3),
            marker=dict(color="#f2be35", size=10, line=dict(color="#3b4a56", width=1.5)),
            hovertemplate="K = %{x}<br>Inertia: %{y:.2f}<extra></extra>",
        )
    )
    fig = _apply_Sigma_layout(fig, "Kurva Elbow (Inertia / WCSS vs Jumlah Cluster K)", height=310)
    fig.update_xaxes(title="Jumlah Cluster (K)", dtick=1)
    fig.update_yaxes(title="Inertia (WCSS)")
    return fig


def make_k_distance_fig(k_dists: np.ndarray, current_eps: float) -> go.Figure:
    fig = go.Figure(
        go.Scatter(
            x=list(range(len(k_dists))),
            y=k_dists,
            mode="lines",
            name="k-Distance",
            line=dict(color="#7ebd46", width=2.5),
            hovertemplate="Titik terurut #%{x}<br>Jarak: %{y:.3f}<extra></extra>",
        )
    )
    fig.add_hline(
        y=current_eps,
        line_dash="dash",
        line_color="#ef7e7e",
        line_width=2,
        annotation_text=f"eps = {current_eps:.3f}",
        annotation_position="top left",
    )
    fig = _apply_Sigma_layout(fig, "Grafik k-Distance untuk Evaluasi Epsilon DBSCAN", height=310)
    fig.update_xaxes(title="Observasi Terurut")
    fig.update_yaxes(title="Jarak ke Tetangga ke-k")
    return fig

import numpy as np
import plotly.graph_objects as go
from sklearn.decomposition import PCA

from src.config import Sigma_PALETTE, NOISE_COLOR


def scatter_3d_clusters(X, labels, title="Visualisasi 3D Cluster"):
    """Scatter 3D untuk hasil clustering. Kalau fitur > 3, direduksi pakai PCA."""
    X = np.asarray(X)
    if X.shape[1] < 3:
        return None  # minimal butuh 3 kolom numerik

    if X.shape[1] > 3:
        coords = PCA(n_components=3).fit_transform(X)
        axes = ["PC1", "PC2", "PC3"]
    else:
        coords = X
        axes = ["X", "Y", "Z"]

    labels = np.asarray(labels)
    fig = go.Figure()
    for i, lab in enumerate(sorted(set(labels))):
        mask = labels == lab
        is_noise = lab == -1  # noise pada DBSCAN
        fig.add_trace(go.Scatter3d(
            x=coords[mask, 0], y=coords[mask, 1], z=coords[mask, 2],
            mode="markers",
            name="Noise" if is_noise else f"Cluster {lab}",
            marker=dict(
                size=4,
                opacity=0.85,
                color=NOISE_COLOR if is_noise else Sigma_PALETTE[i % len(Sigma_PALETTE)],
            ),
        ))

    fig.update_layout(
        title=title,
        scene=dict(xaxis_title=axes[0], yaxis_title=axes[1], zaxis_title=axes[2]),
        margin=dict(l=0, r=0, t=40, b=0),
        height=600,
    )
    return fig