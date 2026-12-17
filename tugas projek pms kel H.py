"""Tugas Projek PMS Kel H — SigmaML Studio (Streamlit)."""

from __future__ import annotations

import html
from typing import Any, Dict

import pandas as pd
import streamlit as st
from sklearn.preprocessing import StandardScaler

from src.charts import (
    make_actual_vs_predicted_fig,
    make_class_comparison_fig,
    make_cluster_scatter_fig,
    make_cluster_size_fig,
    make_confusion_matrix_fig,
    make_elbow_fig,
    make_feature_importance_fig,
    make_k_distance_fig,
    make_residual_fig,
    scatter_3d_clusters,
)
from src.config import (
    APP_NAME,
    APP_SUBTITLE,
    MAX_COLS,
    MAX_FILE_MB,
    MAX_ROWS,
    PROJECT_LABEL,
    SIDEBAR_SUBTITLE,
    TEAM_MEMBERS,
    TEAM_NAME,
)
from src.data_utils import (
    build_column_summary,
    build_sample_dataset,
    df_to_csv_bytes,
    get_column_types,
    load_and_validate_csv,
)
from src.ml_supervised import run_supervised_experiment
from src.ml_unsupervised import (
    compute_k_distance_and_suggested_eps,
    prepare_numeric_matrix,
    run_unsupervised_experiment,
)
from src.styles import inject_Sigma_theme

st.set_page_config(
    page_title=f"{APP_NAME} — {PROJECT_LABEL}",
    page_icon="🌸",
    layout="wide",
    initial_sidebar_state="expanded",
)

NAV_HOME = "Home"
NAV_UPLOAD = "Upload Data"
NAV_SUP = "Supervised"
NAV_UNSUP = "Unsupervised"
NAV_RESULTS = "Results & CSV"

NAV_PAGES = [NAV_HOME, NAV_UPLOAD, NAV_SUP, NAV_UNSUP, NAV_RESULTS]


def show_df(data, **kwargs) -> None:
    """Tampilkan tabel dengan sel krem solid agar tidak menyatu dengan latar biru."""
    kwargs.setdefault("use_container_width", True)
    try:
        styled = data.style.set_properties(
            **{"background-color": "#fffdf7", "color": "#314250"}
        )
        st.dataframe(styled, **kwargs)
    except Exception:
        # Fallback (mis. kolom/indeks tidak unik tidak didukung Styler)
        st.dataframe(data, **kwargs)


def init_state() -> None:
    defaults = {
        "page": NAV_HOME,
        "df": None,
        "dataset_meta": None,
        "supervised_result": None,
        "unsupervised_result": None,
        "history": [],
        "dbscan_eps": 0.65,
        "last_uploaded_sig": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def go_to(page_name: str) -> None:
    st.session_state["page"] = page_name


def set_dataset(df, meta: Dict[str, Any]) -> None:
    st.session_state["df"] = df
    st.session_state["dataset_meta"] = meta
    st.session_state["supervised_result"] = None
    st.session_state["unsupervised_result"] = None
    for stale_key in ("sup_target", "unsup_page_fx", "unsup_page_fy", "res_unsup_fx", "res_unsup_fy"):
        st.session_state.pop(stale_key, None)


def load_sample_cb(sample_key: str) -> None:
    df, meta = build_sample_dataset(sample_key)
    set_dataset(df, meta)
    st.toast(f"Sample '{meta['file_name']}' berhasil dimuat ({len(df)} baris)!")


def suggest_eps_cb(feature_cols, missing_strategy: str, scaling: str, min_samples: int, metric: str) -> None:
    try:
        X_scaled, _, _ = prepare_numeric_matrix(
            st.session_state["df"], feature_cols, missing_strategy, scaling
        )
        _, eps_guess = compute_k_distance_and_suggested_eps(X_scaled, min_samples, metric)
        eps_clamped = min(50.0, max(0.05, float(eps_guess)))
        st.session_state["dbscan_eps"] = eps_clamped
        st.toast(f"Saran otomatis epsilon: {eps_clamped}")
    except Exception as exc:
        st.toast(f"Gagal menghitung saran eps: {exc}")


def render_top_banner() -> None:
    df = st.session_state["df"]
    meta = st.session_state["dataset_meta"]
    if df is not None and meta is not None:
        safe_name = html.escape(str(meta["file_name"]))
        pill_html = f"Dataset Aktif: 🌸 {safe_name} ({len(df):,} baris × {len(df.columns)} kolom)"
    else:
        pill_html = "Dataset Aktif: Belum ada file CSV dimuat"

    banner_html = (
        '<div class="Sigma-hero-banner">'
        '<div class="hero-top-row">'
        '<div class="hero-brand">'
        '<div class="hero-flower">🌸</div>'
        '<div>'
        f'<div class="hero-brand-name">{APP_NAME}</div>'
        f'<span class="hero-brand-pill">{TEAM_NAME}</span>'
        '</div>'
        '</div>'
        f'<div class="hero-dataset-pill">{pill_html}</div>'
        '</div>'
        '<div class="hero-badges-row">'
        '<span class="hero-chip coral">✿ Supervised</span>'
        '<span class="hero-chip sunny">✦ Clustering</span>'
        '<span class="hero-chip sky">CSV Export</span>'
        '</div>'
        '</div>'
    )
    st.markdown(banner_html, unsafe_allow_html=True)


def render_sidebar() -> str:
    with st.sidebar:
        sb_brand = (
            '<div class="sidebar-brand-inline">'
            '<span class="sb-flower">🌸</span>'
            '<div>'
            f'<div class="sb-title">{APP_NAME}</div>'
            f'<div class="sb-sub">{SIDEBAR_SUBTITLE}</div>'
            '</div>'
            '</div>'
        )
        st.markdown(sb_brand, unsafe_allow_html=True)

        selected_page = st.radio(
            "Navigasi Modul",
            options=NAV_PAGES,
            key="page",
            label_visibility="collapsed",
        )

        df = st.session_state["df"]
        meta = st.session_state["dataset_meta"]
        sup = st.session_state["supervised_result"]
        unsup = st.session_state["unsupervised_result"]

        if df is not None and meta is not None:
            ds_name_html = html.escape(str(meta["file_name"]))
            ds_meta_html = f"{len(df):,} baris × {len(df.columns)} kolom"
        else:
            ds_name_html = "Belum ada dataset"
            ds_meta_html = f"CSV ≤ {MAX_FILE_MB} MB · {MAX_ROWS:,} baris"

        if sup:
            sup_status = (
                f"Acc {sup['metrics']['accuracy']*100:.1f}%"
                if sup["task_type"] == "classification"
                else f"R² {sup['metrics']['r2']:.2f}"
            )
        else:
            sup_status = "Belum"
        unsup_status = f"{unsup['metrics']['valid_clusters']} cluster" if unsup else "Belum"

        ds_card = (
            '<div class="sidebar-dataset-card">'
            '<div class="sdc-head">Dataset Aktif</div>'
            f'<div class="sdc-name">🌸 {ds_name_html}</div>'
            f'<div class="sdc-meta">{ds_meta_html}</div>'
            '<div class="sdc-divider"></div>'
            f'<div class="sdc-stat"><span>Supervised</span><strong>{sup_status}</strong></div>'
            f'<div class="sdc-stat"><span>Clustering</span><strong>{unsup_status}</strong></div>'
            f'<div class="sdc-stat"><span>Tim</span><strong>{TEAM_NAME}</strong></div>'
            '</div>'
        )
        st.markdown(ds_card, unsafe_allow_html=True)

    return selected_page


def render_need_dataset(module_name: str) -> None:
    safe_mod = html.escape(module_name)
    st.markdown(
        '<div class="Sigma-card no-ribbon" style="text-align:center;padding:34px 24px;">'
        '<div class="pc-title" style="font-size:1.25rem;">Dataset Belum Tersedia</div>'
        f'<p class="pc-desc">Silakan unggah dataset CSV di halaman <b>Upload Data</b> atau muat sample dataset untuk menjalankan <b>{safe_mod}</b>.</p>'
        '</div>',
        unsafe_allow_html=True,
    )
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.button("Upload Data", type="primary", use_container_width=True, on_click=go_to, args=(NAV_UPLOAD,))
    with c2:
        st.button("Sample Iris", use_container_width=True, on_click=load_sample_cb, args=("iris",))
    with c3:
        st.button("Sample Regresi", use_container_width=True, on_click=load_sample_cb, args=("student_regression",))
    with c4:
        st.button("Sample Clustering", use_container_width=True, on_click=load_sample_cb, args=("mall_clustering",))


def cloud_bar_html(icon: str, title: str, badge_text: str) -> str:
    return (
        '<div class="cloud-bar">'
        f'<span class="cloud-bar-title">{(icon + " " if icon else "")}{html.escape(title)}</span>'
        f'<span class="cloud-bar-right"><span class="cloud-count">{html.escape(badge_text)}</span><span class="cloud-arrow">→</span></span>'
        '</div>'
    )


# =========================================================
# A. HOME PAGE
# =========================================================
def render_home_page() -> None:
    df = st.session_state["df"]
    sup = st.session_state["supervised_result"]
    unsup = st.session_state["unsupervised_result"]

    left_col, right_col = st.columns([1.38, 1.0], gap="large")

    with left_col:
        st.markdown(
            cloud_bar_html("🌸", f"Selamat Datang di {APP_NAME}", "4 Modul"),
            unsafe_allow_html=True,
        )

        about_html = (
            '<div class="Sigma-card">'
            '<div class="pc-title">Tentang Aplikasi</div>'
            '<p class="pc-desc">'
            'Aplikasi web interaktif untuk melakukan analisis <b>Supervised Learning</b> (Klasifikasi &amp; Regresi) '
            'dan <b>Unsupervised Learning</b> (Standard &amp; Advanced Clustering) mulai dari unggah dataset CSV, '
            'konfigurasi parameter, visualisasi interaktif, hingga unduh hasil dalam format CSV tanpa perlu menulis kode.'
            '</p>'
            '<div class="pc-foot">'
            '<span class="pc-pill blue">NO-CODE ML</span>'
            '<span class="pc-flower" style="color:#5ea8df;">✿</span>'
            '</div>'
            '</div>'
        )
        st.markdown(about_html, unsafe_allow_html=True)

        r1c1, r1c2 = st.columns(2, gap="medium")
        with r1c1:
            st.markdown(
                '<div class="Sigma-card ribbon-green">'
                '<div class="pc-title">Supervised Learning</div>'
                '<p class="pc-desc">Klasifikasi &amp; Regresi (Random Forest, KNN, Decision Tree, Logistic/Linear Ridge) dengan metrik &amp; visualisasi interaktif.</p>'
                '<div class="pc-foot">'
                '<span class="pc-pill blue">KLASIFIKASI &amp; REGRESI</span>'
                '<span class="pc-flower" style="color:#7fbe47;">✿</span>'
                '</div>'
                '</div>',
                unsafe_allow_html=True,
            )
            st.button("Buka Supervised →", key="home_go_sup", use_container_width=True, on_click=go_to, args=(NAV_SUP,))

        with r1c2:
            st.markdown(
                '<div class="Sigma-card ribbon-coral">'
                '<div class="pc-title">Unsupervised Learning</div>'
                '<p class="pc-desc">Standard &amp; Advanced Clustering (K-Means, DBSCAN, Agglomerative Hierarchical, GMM) dengan PCA 2D &amp; 3D serta metrik cluster.</p>'
                '<div class="pc-foot">'
                '<span class="pc-pill coral">ADVANCED CLUSTERING</span>'
                '<span class="pc-flower" style="color:#f2be35;">✿</span>'
                '</div>'
                '</div>',
                unsafe_allow_html=True,
            )
            st.button("Buka Unsupervised →", key="home_go_unsup", use_container_width=True, on_click=go_to, args=(NAV_UNSUP,))

        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

        r2c1, r2c2 = st.columns(2, gap="medium")
        with r2c1:
            st.markdown(
                '<div class="Sigma-card">'
                '<div class="pc-title">Upload Data CSV</div>'
                '<p class="pc-desc">Unggah file CSV (maks. 5 MB, 5.000 baris, 30 fitur), preview tabel, deteksi tipe kolom, dan statistik missing values.</p>'
                '<div class="pc-foot">'
                '<span class="pc-pill green">UPLOAD DATA</span>'
                '<span class="pc-flower" style="color:#5ea8df;">✿</span>'
                '</div>'
                '</div>',
                unsafe_allow_html=True,
            )
            st.button("Buka Upload Data →", key="home_go_upload", use_container_width=True, on_click=go_to, args=(NAV_UPLOAD,))

        with r2c2:
            st.markdown(
                '<div class="Sigma-card ribbon-yellow">'
                '<div class="pc-title">Results &amp; CSV Export</div>'
                '<p class="pc-desc">Ringkasan evaluasi model, tabel hasil prediksi atau keanggotaan cluster, riwayat eksekusi, dan tombol unduh CSV.</p>'
                '<div class="pc-foot">'
                '<span class="pc-pill yellow">CSV EXPORT</span>'
                '<span class="pc-flower" style="color:#ef7e7e;">✿</span>'
                '</div>'
                '</div>',
                unsafe_allow_html=True,
            )
            st.button("Buka Results →", key="home_go_res", use_container_width=True, on_click=go_to, args=(NAV_RESULTS,))

    with right_col:
        st.markdown(
            cloud_bar_html("", "Anggota Kelompok", f"{len(TEAM_MEMBERS)}"),
            unsafe_allow_html=True,
        )

        member_rows = []
        for m in TEAM_MEMBERS:
            member_rows.append(
                '<div class="member-item">'
                f'<div class="member-circle" style="background:{m["color"]};">{html.escape(m["initials"])}</div>'
                '<div class="member-meta">'
                f'<div class="member-full">{html.escape(m["name"])}</div>'
                f'<div class="member-sub">{html.escape(m["role"])}</div>'
                '</div>'
                f'<span class="member-nim-badge">{html.escape(m["nim"])}</span>'
                '</div>'
            )

        members_card_html = (
            '<div class="Sigma-card ribbon-yellow" style="padding-top:10px;padding-bottom:10px;">'
            + "".join(member_rows)
            + '</div>'
        )
        st.markdown(members_card_html, unsafe_allow_html=True)

        p_data = 100 if df is not None else 8
        p_sup = 100 if sup is not None else 6
        p_unsup = 100 if unsup is not None else 6
        p_res = 100 if (sup is not None or unsup is not None) else 6

        progress_html = (
            '<div class="Sigma-card no-ribbon">'
            '<div class="pc-title" style="margin-bottom:10px;">Progres Analisis</div>'
            '<div class="Sigma-prog-wrap">'
            f'<div class="Sigma-prog-head"><span>1. Upload Data</span><span>{"100%" if df is not None else "0%"}</span></div>'
            f'<div class="Sigma-prog-track"><div class="Sigma-prog-fill" style="width:{p_data}%;"></div></div>'
            '</div>'
            '<div class="Sigma-prog-wrap">'
            f'<div class="Sigma-prog-head"><span>2. Supervised</span><span>{"100%" if sup else "0%"}</span></div>'
            f'<div class="Sigma-prog-track"><div class="Sigma-prog-fill green" style="width:{p_sup}%;"></div></div>'
            '</div>'
            '<div class="Sigma-prog-wrap">'
            f'<div class="Sigma-prog-head"><span>3. Unsupervised</span><span>{"100%" if unsup else "0%"}</span></div>'
            f'<div class="Sigma-prog-track"><div class="Sigma-prog-fill yellow" style="width:{p_unsup}%;"></div></div>'
            '</div>'
            '<div class="Sigma-prog-wrap" style="margin-bottom:0;">'
            f'<div class="Sigma-prog-head"><span>4. Results &amp; CSV</span><span>{"Siap" if (sup or unsup) else "Menunggu"}</span></div>'
            f'<div class="Sigma-prog-track"><div class="Sigma-prog-fill coral" style="width:{p_res}%;"></div></div>'
            '</div>'
            '</div>'
        )
    st.markdown(progress_html, unsafe_allow_html=True)

    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
    st.markdown(
        cloud_bar_html("", "Pembagian Tugas Kelompok", f"{len(TEAM_MEMBERS)} Anggota"),
        unsafe_allow_html=True,
    )

    tugas_list = [
        (
            1,
            "Asrowi Nan Syah",
            "Home & Navigasi Aplikasi",
            "Membuat halaman Home, deskripsi aplikasi, informasi anggota kelompok, sidebar, dan navigasi antarmodul.",
        ),
        (
            2,
            "Nabila Rahmalia Putri",
            "Supervised Learning",
            "Mengembangkan modul supervised learning, pemilihan target dan fitur, algoritma klasifikasi/regresi, pengaturan parameter, training-testing, serta evaluasi model.",
        ),
        (
            3,
            "Faza Faishal Dafi Fadillah",
            "Unsupervised Learning",
            "Mengembangkan modul unsupervised learning, pemilihan fitur, algoritma clustering, pengaturan parameter, hasil cluster, visualisasi, dan evaluasi clustering.",
        ),
        (
            4,
            "Meiliani Wisudawaty Dorce Ayu Sahoo",
            "Upload Data & Preprocessing",
            "Membuat fitur upload CSV, preview dataset, informasi dasar dataset, pengecekan missing values, dan preprocessing data.",
        ),
        (
            5,
            "Adhelia Larasati",
            "Results, Visualisasi & Deployment",
            "Mengembangkan halaman Results, tabel hasil analisis, visualisasi, fitur download CSV, membantu integrasi aplikasi, deployment, dan dokumentasi GitHub.",
        ),
    ]

    tugas_rows = "".join(
        f'<tr style="border-bottom:1px solid #eadfcb;">'
        f'<td style="padding:10px 12px;text-align:center;font-weight:700;color:#314250;vertical-align:top;">{no}</td>'
        f'<td style="padding:10px 12px;font-weight:600;color:#314250;vertical-align:top;">{html.escape(nama)}</td>'
        f'<td style="padding:10px 12px;font-weight:600;color:#314250;vertical-align:top;">{html.escape(tugas)}</td>'
        f'<td style="padding:10px 12px;color:#4a5a68;line-height:1.5;vertical-align:top;">{html.escape(detail)}</td>'
        f'</tr>'
        for no, nama, tugas, detail in tugas_list
    )

    tugas_card_html = (
        '<div class="Sigma-card no-ribbon" style="overflow-x:auto;padding:12px 16px;">'
        '<table style="width:100%;border-collapse:collapse;font-size:0.92rem;text-align:left;">'
        '<thead>'
        '<tr style="border-bottom:2px solid #d9cbb3;color:#314250;">'
        '<th style="padding:10px 12px;width:52px;text-align:center;">No.</th>'
        '<th style="padding:10px 12px;width:22%;">Nama Anggota</th>'
        '<th style="padding:10px 12px;width:22%;">Pembagian Tugas</th>'
        '<th style="padding:10px 12px;">Detail Pekerjaan</th>'
        '</tr>'
        '</thead>'
        f'<tbody>{tugas_rows}</tbody>'
        '</table>'
        '</div>'
    )
    st.markdown(tugas_card_html, unsafe_allow_html=True)


# =========================================================
# B. UPLOAD DATA PAGE
# =========================================================
def render_upload_page() -> None:
    st.markdown(cloud_bar_html("", "Upload & Inspeksi Dataset CSV", f"Maks. {MAX_FILE_MB} MB"), unsafe_allow_html=True)

    with st.container(border=True, key="upload_box"):
        uploaded = st.file_uploader(
            f"Unggah file dataset berformat .csv (maks. {MAX_FILE_MB} MB, {MAX_ROWS:,} baris, {MAX_COLS} variabel)",
            type=["csv"],
            help="Mendukung delimiter koma (,) maupun titik-koma (;).",
        )
        if uploaded is not None:
            uploaded_sig = f"{uploaded.name}:{len(uploaded.getvalue())}"
            if st.session_state.get("last_uploaded_sig") != uploaded_sig:
                try:
                    df_new, meta_new = load_and_validate_csv(uploaded)
                    st.session_state["last_uploaded_sig"] = uploaded_sig
                    set_dataset(df_new, meta_new)
                    st.success(
                        f"File **{meta_new['file_name']}** berhasil dimuat "
                        f"({len(df_new):,} baris × {len(df_new.columns)} kolom, delimiter `{meta_new['delimiter']}`)."
                    )
                except ValueError as err:
                    st.session_state["last_uploaded_sig"] = uploaded_sig
                    st.error(str(err))

        st.markdown("**Atau coba cepat dengan dataset contoh opsional:**")
        sc1, sc2, sc3 = st.columns(3)
        with sc1:
            st.button("Iris (Klasifikasi)", use_container_width=True, on_click=load_sample_cb, args=("iris",))
        with sc2:
            st.button("Skor Ujian (Regresi)", use_container_width=True, on_click=load_sample_cb, args=("student_regression",))
        with sc3:
            st.button("Segmentasi Pelanggan (Clustering)", use_container_width=True, on_click=load_sample_cb, args=("mall_clustering",))

    df = st.session_state["df"]
    meta = st.session_state["dataset_meta"]
    if df is None:
        st.info("Unggah file CSV atau pilih salah satu dataset contoh di atas untuk melihat informasi dan preview dataset.")
        return

    num_cols, cat_cols = get_column_types(df)
    total_missing = int(df.isna().sum().sum())
    total_cells = df.shape[0] * df.shape[1]
    missing_pct = (total_missing / total_cells * 100) if total_cells > 0 else 0.0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Jumlah Observasi", f"{len(df):,}", f"Batas {MAX_ROWS:,} baris")
    c2.metric("Jumlah Variabel", f"{len(df.columns)}", f"{len(num_cols)} numerik · {len(cat_cols)} kategorikal")
    c3.metric("Missing Values", f"{total_missing:,}", f"{missing_pct:.2f}% dari total sel")
    c4.metric("Ukuran File", f"{meta['size_bytes'] / 1024:.1f} KB", f"Delimiter '{meta['delimiter']}'")

    st.markdown(cloud_bar_html("", "Ringkasan Variabel & Missing Values", f"{len(df.columns)} kolom"), unsafe_allow_html=True)
    summary_df = build_column_summary(df)
    show_df(summary_df, use_container_width=True, hide_index=True)

    st.markdown(cloud_bar_html("", "Preview Dataset", f"{len(df):,} baris"), unsafe_allow_html=True)
    n_preview = st.slider("Jumlah baris preview", min_value=5, max_value=min(100, len(df)), value=min(20, len(df)))
    show_df(df.head(n_preview), use_container_width=True)

    nc1, nc2 = st.columns(2)
    with nc1:
        st.button("Lanjut ke Supervised →", type="primary", use_container_width=True, on_click=go_to, args=(NAV_SUP,))
    with nc2:
        st.button("Lanjut ke Unsupervised →", use_container_width=True, on_click=go_to, args=(NAV_UNSUP,))


# =========================================================
# C. SUPERVISED RESULTS BLOCK
# =========================================================
def render_supervised_result_block(res: Dict[str, Any], key_prefix: str = "sup") -> None:
    m = res["metrics"]
    is_cls = res["task_type"] == "classification"

    if res.get("warning_msg"):
        st.warning(res["warning_msg"])

    st.success(
        f"Model **{res['algorithm']}** selesai dilatih pada **{res['train_count']}** data training "
        f"dan diuji pada **{res['test_count']}** data testing ({res['elapsed_ms']} ms)."
        + (f" ({res['dropped_rows']} baris kosong dihapus.)" if res["dropped_rows"] > 0 else "")
    )

    if is_cls:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Accuracy", f"{m['accuracy'] * 100:.2f}%", f"{m['correct_count']}/{m['total_count']} benar")
        c2.metric("Precision (Macro)", f"{m['precision_macro'] * 100:.2f}%", f"{len(m['classes'])} kelas")
        c3.metric("Recall (Macro)", f"{m['recall_macro'] * 100:.2f}%", "Rata-rata kelas")
        c4.metric("F1-Score (Macro)", f"{m['f1_macro'] * 100:.2f}%", "Harmonic mean")

        p1, p2 = st.columns(2)
        with p1:
            st.plotly_chart(make_confusion_matrix_fig(m["confusion_matrix"], m["classes"]), use_container_width=True)
        with p2:
            st.plotly_chart(make_class_comparison_fig(res["y_test"], res["y_pred"], m["classes"]), use_container_width=True)

        st.markdown("**Metrik Evaluasi per Kelas**")
        show_df(m["per_class_df"], use_container_width=True, hide_index=True)
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("R² Score", f"{m['r2']:.4f}", "Koef. determinasi")
        c2.metric("RMSE", f"{m['rmse']:.4f}", "Root Mean Sq. Error")
        c3.metric("MAE", f"{m['mae']:.4f}", "Mean Absolute Error")
        c4.metric("MSE", f"{m['mse']:.4f}", "Mean Squared Error")

        p1, p2 = st.columns(2)
        with p1:
            st.plotly_chart(make_actual_vs_predicted_fig(res["y_test"], res["y_pred"]), use_container_width=True)
        with p2:
            st.plotly_chart(make_residual_fig(res["y_test"], res["y_pred"], m["rmse"]), use_container_width=True)

    if res["importance_df"] is not None:
        st.plotly_chart(make_feature_importance_fig(res["importance_df"]), use_container_width=True)

    st.markdown("**Tabel Hasil Prediksi (Data Testing)**")
    show_df(res["predictions_df"].head(100), use_container_width=True)

    slug = res["algorithm"].lower().replace(" ", "_").replace("(", "").replace(")", "")
    st.download_button(
        label="Download Hasil Prediksi Supervised (.csv)",
        data=df_to_csv_bytes(res["predictions_df"]),
        file_name=f"SigmaML_supervised_{slug}.csv",
        mime="text/csv",
        key=f"{key_prefix}_dl_sup_csv",
    )


# =========================================================
# C. SUPERVISED LEARNING PAGE
# =========================================================
def render_supervised_page() -> None:
    st.markdown(cloud_bar_html("", "Supervised Learning", "Klasifikasi & Regresi"), unsafe_allow_html=True)

    df = st.session_state["df"]
    if df is None:
        render_need_dataset("Supervised Learning")
        return

    num_cols, _ = get_column_types(df)
    # Layout vertikal: konfigurasi di atas, hasil di bawah (lebar penuh)
    cfg_col = st.container()
    res_col = st.container()

    with cfg_col:
        with st.container(border=True, key="cfg_sup"):
            st.markdown("### Konfigurasi Model")

            target_col = st.selectbox(
                "Variabel Target (y)",
                options=list(df.columns),
                index=len(df.columns) - 1,
                key="sup_target",
            )

            target_is_num = target_col in num_cols
            n_unique = int(df[target_col].nunique(dropna=True))
            auto_task = "classification" if (not target_is_num or n_unique <= 10) else "regression"

            if target_is_num and n_unique <= 15:
                task_label = st.radio(
                    "Jenis Kasus",
                    options=["Klasifikasi", "Regresi"],
                    index=0 if auto_task == "classification" else 1,
                    horizontal=True,
                )
                task_type = "classification" if task_label == "Klasifikasi" else "regression"
            else:
                task_type = auto_task
                st.caption(
                    f"Jenis kasus terdeteksi otomatis: **{'Klasifikasi' if task_type == 'classification' else 'Regresi'}** "
                    f"({n_unique} nilai unik)."
                )

            available_features = [c for c in df.columns if c != target_col]
            feature_cols = st.multiselect(
                "Variabel Fitur (X)",
                options=available_features,
                default=available_features,
            )

            missing_map = {
                "Imputasi Mean / Modus": "impute_mean",
                "Imputasi Median / Modus": "impute_median",
                "Hapus Baris Kosong": "drop",
            }
            missing_strategy = missing_map[st.selectbox("Penanganan Missing Values", list(missing_map.keys()))]

            scaling_map = {
                "StandardScaler (Z-score)": "standard",
                "MinMaxScaler [0, 1]": "minmax",
                "Tanpa Scaling": "none",
            }
            scaling = scaling_map[st.selectbox("Feature Scaling", list(scaling_map.keys()))]

            train_pct = st.slider("Proporsi Data Training (%)", min_value=60, max_value=90, value=80, step=5)
            st.caption(f"Split: **{train_pct}% Training** / **{100 - train_pct}% Testing**")

            c_seed, c_strat = st.columns(2)
            with c_seed:
                random_state = st.number_input("Random Seed", min_value=0, max_value=9999, value=42, step=1)
            with c_strat:
                use_stratify = (
                    st.checkbox("Stratified Split", value=True)
                    if task_type == "classification"
                    else False
                )

            algo_options = (
                [
                    "Decision Tree Classifier",
                    "K-Nearest Neighbors (KNN)",
                    "Logistic Regression",
                    "Random Forest Classifier",
                ]
                if task_type == "classification"
                else [
                    "Linear Regression",
                    "Decision Tree Regressor",
                    "K-Nearest Neighbors Regressor",
                    "Random Forest Regressor",
                ]
            )
            algorithm = st.selectbox("Pilih Algoritma", options=algo_options)

            params: Dict[str, Any] = {}
            st.markdown("**Parameter Dasar Algoritma**")
            if "Decision Tree" in algorithm:
                params["max_depth"] = st.slider("max_depth", 1, 15, 5)
                params["min_samples_split"] = st.slider("min_samples_split", 2, 20, 4)
            elif "K-Nearest Neighbors" in algorithm:
                params["n_neighbors"] = st.slider("n_neighbors (K)", 1, 25, 5)
                params["metric"] = st.selectbox("metric jarak", ["euclidean", "manhattan"])
            elif algorithm == "Logistic Regression":
                params["C"] = st.number_input("C (Inverse Regularization)", min_value=0.01, max_value=100.0, value=1.0, step=0.1)
                params["max_iter"] = st.slider("max_iter", 100, 1000, 500, step=50)
            elif algorithm == "Linear Regression":
                params["alpha"] = st.number_input("alpha (Ridge L2, 0 = OLS murni)", min_value=0.0, max_value=100.0, value=0.0, step=0.1)
            elif "Random Forest" in algorithm:
                params["n_estimators"] = st.slider("n_estimators (jumlah pohon)", 20, 200, 100, step=10)
                params["max_depth"] = st.slider("max_depth", 2, 15, 6)

            run_clicked = st.button("Jalankan Supervised Learning", type="primary", use_container_width=True)

    with res_col:
        if run_clicked:
            try:
                with st.spinner("Melatih model dan menghitung metrik evaluasi..."):
                    res = run_supervised_experiment(
                        df=df,
                        target_col=target_col,
                        feature_cols=feature_cols,
                        task_type=task_type,
                        algorithm=algorithm,
                        params=params,
                        missing_strategy=missing_strategy,
                        scaling=scaling,
                        train_ratio=train_pct / 100.0,
                        random_state=int(random_state),
                        use_stratify=use_stratify,
                    )
                st.session_state["supervised_result"] = res
                summary = (
                    f"Acc: {res['metrics']['accuracy']*100:.2f}% | F1: {res['metrics']['f1_macro']*100:.2f}%"
                    if res["task_type"] == "classification"
                    else f"R²: {res['metrics']['r2']:.4f} | RMSE: {res['metrics']['rmse']:.3f}"
                )
                st.session_state["history"].append(
                    {
                        "Waktu": res["timestamp"],
                        "Modul": "Supervised",
                        "Dataset": st.session_state["dataset_meta"]["file_name"],
                        "Algoritma": res["algorithm"],
                        "Ringkasan": summary,
                    }
                )
            except Exception as exc:
                st.error(f"Gagal menjalankan analisis Supervised Learning: {exc}")

        sup_res = st.session_state["supervised_result"]
        if sup_res is not None:
            render_supervised_result_block(sup_res, key_prefix="sup_page")
        else:
            st.markdown(
                '<div class="Sigma-card no-ribbon" style="text-align:center;padding:60px 24px;">'
                '<div class="pc-title" style="font-size:1.2rem;">Siap Menjalankan Analisis Supervised</div>'
                '<p class="pc-desc">Pilih target, fitur, algoritma, dan proporsi train/test di panel kiri, lalu tekan tombol <b>Jalankan Supervised Learning</b>.</p>'
                '</div>',
                unsafe_allow_html=True,
            )


# =========================================================
# D. UNSUPERVISED RESULTS BLOCK
# =========================================================
def render_unsupervised_result_block(res: Dict[str, Any], key_prefix: str = "unsup") -> None:
    m = res["metrics"]
    extra = res["extra_metrics"]

    st.success(
        f"Analisis **{res['algorithm']}** selesai pada **{res['row_count']}** observasi × "
        f"**{len(res['feature_cols'])}** fitur ({m['valid_clusters']} cluster valid, {res['elapsed_ms']} ms)."
        + (f" ({res['dropped_rows']} baris kosong dihapus.)" if res["dropped_rows"] > 0 else "")
    )

    if m["silhouette"] is None:
        st.warning(
            "Jumlah cluster valid yang terbentuk kurang dari 2 (mis. seluruh data menjadi 1 cluster atau noise). "
            "Silakan sesuaikan parameter seperti **eps** atau **min_samples** agar metrik separasi dapat dihitung."
        )
    elif m["sampled_silhouette"]:
        st.info("Silhouette Score dihitung menggunakan subsample 1.000 observasi agar tetap cepat pada CPU.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Silhouette Score",
        f"{m['silhouette']:.4f}" if m["silhouette"] is not None else "N/A",
        "Lebih tinggi lebih baik [-1, 1]",
    )
    c2.metric(
        "Davies-Bouldin Index",
        f"{m['davies_bouldin']:.4f}" if m["davies_bouldin"] is not None else "N/A",
        "Lebih rendah lebih baik",
    )
    c3.metric(
        "Calinski-Harabasz",
        f"{m['calinski_harabasz']:.1f}" if m["calinski_harabasz"] is not None else "N/A",
        "Lebih tinggi lebih baik",
    )
    if "Inertia (WCSS)" in extra:
        c4.metric("Inertia (WCSS)", f"{extra['Inertia (WCSS)']:.1f}", f"{extra['Iterasi']} iterasi")
    elif "Noise / Outlier" in extra:
        c4.metric("Noise / Outlier", f"{extra['Noise / Outlier']}", f"{extra['Noise (%)']}% dari data")
    elif "BIC" in extra:
        c4.metric("BIC Score", f"{extra['BIC']:.1f}", f"AIC: {extra['AIC']:.1f}")
    else:
        c4.metric("Linkage", str(extra.get("Linkage", "-")), f"{m['valid_clusters']} cluster")

    axis_mode = st.radio(
        "Mode Sumbu Scatter Plot",
        options=["Proyeksi PCA 2D", "Pilih 2 Fitur Asli"],
        horizontal=True,
        key=f"{key_prefix}_axis_mode",
    )
    if axis_mode == "Proyeksi PCA 2D":
        er0, er1 = res["explained_ratio"]
        x_col, y_col = "PC1", "PC2"
        x_label, y_label = f"PC1 ({er0*100:.1f}%)", f"PC2 ({er1*100:.1f}%)"
    else:
        ax1, ax2 = st.columns(2)
        with ax1:
            x_col = st.selectbox("Sumbu X", res["feature_cols"], index=0, key=f"{key_prefix}_fx")
        with ax2:
            y_col = st.selectbox("Sumbu Y", res["feature_cols"], index=min(1, len(res["feature_cols"]) - 1), key=f"{key_prefix}_fy")
        x_label, y_label = x_col, y_col

    p1, p2 = st.columns([1.25, 1.0])
    with p1:
        st.plotly_chart(
            make_cluster_scatter_fig(res["plot_df"], x_col, y_col, x_label, y_label),
            use_container_width=True,
        )
    with p2:
        st.plotly_chart(make_cluster_size_fig(res["profile_df"]), use_container_width=True)

    if res.get("elbow_df") is not None:
        st.plotly_chart(make_elbow_fig(res["elbow_df"]), use_container_width=True)
    elif res.get("k_dists") is not None:
        st.plotly_chart(
            make_k_distance_fig(res["k_dists"], float(res["params"].get("eps", 0.6))),
            use_container_width=True,
        )

    # --- Visualisasi 3D ---
    st.markdown("**Visualisasi 3D Cluster**")
    assign_df = res["assignments_df"]
    label_candidates = [c for c in assign_df.columns if "cluster" in str(c).lower()]
    feats = res["feature_cols"]

    if len(feats) < 3:
        st.info("Grafik 3D butuh minimal 3 fitur numerik. Tambahkan fitur di panel konfigurasi.")
    elif not label_candidates:
        st.warning("Kolom label cluster tidak ditemukan di assignments_df.")
    else:
        label_col = label_candidates[0]
        data3d = assign_df[feats + [label_col]].dropna()
        X3d = StandardScaler().fit_transform(data3d[feats].to_numpy(dtype=float))
        fig3d = scatter_3d_clusters(X3d, data3d[label_col].to_numpy())
        if fig3d is not None:
            st.plotly_chart(fig3d, use_container_width=True, key=f"{key_prefix}_3d")

    st.markdown("**Profil Rata-rata Centroid & Keanggotaan Cluster**")
    show_df(res["profile_df"], use_container_width=True, hide_index=True)

    st.markdown("**Preview Data dengan Label Cluster**")
    show_df(res["assignments_df"].head(100), use_container_width=True)

    slug = res["algorithm"].lower().replace(" ", "_").replace("(", "").replace(")", "").replace("/", "_")
    st.download_button(
        label="Download Hasil Clustering (.csv)",
        data=df_to_csv_bytes(res["assignments_df"]),
        file_name=f"SigmaML_clustering_{slug}.csv",
        mime="text/csv",
        key=f"{key_prefix}_dl_unsup_csv",
    )


# =========================================================
# D. UNSUPERVISED LEARNING PAGE
# =========================================================
def render_unsupervised_page() -> None:
    st.markdown(cloud_bar_html("", "Unsupervised Learning", "Advanced Clustering"), unsafe_allow_html=True)

    df = st.session_state["df"]
    if df is None:
        render_need_dataset("Unsupervised Learning")
        return

    num_cols, _ = get_column_types(df)
    if len(num_cols) < 2:
        st.error("Dataset membutuhkan minimal 2 variabel numerik untuk analisis clustering.")
        return

    # Layout vertikal: konfigurasi di atas, hasil di bawah (lebar penuh)
    cfg_col = st.container()
    res_col = st.container()

    with cfg_col:
        with st.container(border=True, key="cfg_unsup"):
            st.markdown("### Konfigurasi Clustering")

            feature_cols = st.multiselect(
                "Pilih Fitur Numerik",
                options=num_cols,
                default=num_cols[: min(6, len(num_cols))],
            )

            missing_map = {
                "Imputasi Mean": "impute_mean",
                "Imputasi Median": "impute_median",
                "Hapus Baris Kosong": "drop",
            }
            missing_strategy = missing_map[st.selectbox("Missing Values", list(missing_map.keys()))]

            scaling_map = {
                "StandardScaler (Disarankan)": "standard",
                "MinMaxScaler [0, 1]": "minmax",
                "Tanpa Scaling": "none",
            }
            scaling = scaling_map[st.selectbox("Standardisasi Fitur", list(scaling_map.keys()))]

            algorithm = st.selectbox(
                "Algoritma Clustering",
                options=[
                    "K-Means Clustering",
                    "DBSCAN (Advanced)",
                    "Agglomerative Hierarchical (Advanced)",
                    "Gaussian Mixture Model / GMM (Advanced)",
                ],
            )

            params: Dict[str, Any] = {}
            st.markdown("**Parameter Dasar Algoritma**")

            if algorithm == "K-Means Clustering":
                params["n_clusters"] = st.slider("Jumlah Cluster (K)", 2, 10, 3)
                params["init"] = st.selectbox("Inisialisasi", ["k-means++", "random"])
                params["max_iter"] = st.slider("Max Iterasi", 50, 500, 200, step=50)
            elif algorithm == "DBSCAN (Advanced)":
                st.info("DBSCAN mendeteksi bentuk cluster non-spherical serta memisahkan outlier sebagai **Noise (-1)**.")
                params["min_samples"] = st.slider("min_samples", 2, 25, 5)
                params["metric"] = st.selectbox("metric jarak", ["euclidean", "manhattan"])
                st.button(
                    "Saran Otomatis Epsilon (k-Distance)",
                    use_container_width=True,
                    on_click=suggest_eps_cb,
                    args=(feature_cols, missing_strategy, scaling, params["min_samples"], params["metric"]),
                )
                params["eps"] = st.number_input(
                    "eps (radius ketetanggaan)",
                    min_value=0.05,
                    max_value=50.0,
                    step=0.05,
                    key="dbscan_eps",
                )
            elif algorithm == "Agglomerative Hierarchical (Advanced)":
                st.info("Clustering hierarkis bottom-up (maks. 2.500 baris agar tetap ringan di CPU).")
                params["n_clusters"] = st.slider("Jumlah Cluster", 2, 10, 3)
                params["linkage"] = st.selectbox("linkage", ["ward", "complete", "average", "single"])
            else:
                st.info("Gaussian Mixture Model (EM) memberikan assignment probabilistik + skor BIC/AIC.")
                params["n_components"] = st.slider("Jumlah Komponen (K)", 2, 10, 3)
                params["covariance_type"] = st.selectbox("covariance_type", ["full", "diag", "spherical"])
                params["max_iter"] = st.slider("Max Iterasi EM", 50, 300, 150, step=25)

            random_state = st.number_input("Random Seed", min_value=0, max_value=9999, value=42, step=1)
            run_clicked = st.button("Jalankan Clustering", type="primary", use_container_width=True)

    with res_col:
        if run_clicked:
            try:
                with st.spinner("Menjalankan clustering dan menghitung metrik evaluasi..."):
                    res = run_unsupervised_experiment(
                        df=df,
                        feature_cols=feature_cols,
                        algorithm=algorithm,
                        params=params,
                        missing_strategy=missing_strategy,
                        scaling=scaling,
                        random_state=int(random_state),
                    )
                st.session_state["unsupervised_result"] = res
                sil_txt = f"{res['metrics']['silhouette']:.3f}" if res["metrics"]["silhouette"] is not None else "N/A"
                st.session_state["history"].append(
                    {
                        "Waktu": res["timestamp"],
                        "Modul": "Unsupervised",
                        "Dataset": st.session_state["dataset_meta"]["file_name"],
                        "Algoritma": res["algorithm"],
                        "Ringkasan": f"Cluster: {res['metrics']['valid_clusters']} | Silhouette: {sil_txt}",
                    }
                )
            except Exception as exc:
                st.error(f"Gagal menjalankan Clustering: {exc}")

        unsup_res = st.session_state["unsupervised_result"]
        if unsup_res is not None:
            render_unsupervised_result_block(unsup_res, key_prefix="unsup_page")
        else:
            st.markdown(
                '<div class="Sigma-card no-ribbon" style="text-align:center;padding:60px 24px;">'
                '<div class="pc-title" style="font-size:1.2rem;">Siap Menjalankan Analisis Clustering</div>'
                '<p class="pc-desc">Pilih minimal 2 fitur numerik dan algoritma clustering (K-Means, DBSCAN, Agglomerative, atau GMM), lalu tekan tombol <b>Jalankan Clustering</b>.</p>'
                '</div>',
                unsafe_allow_html=True,
            )


# =========================================================
# E. RESULTS PAGE
# =========================================================
def render_results_page() -> None:
    sup = st.session_state["supervised_result"]
    unsup = st.session_state["unsupervised_result"]
    history = st.session_state["history"]

    st.markdown(cloud_bar_html("", "Results & Ekspor CSV", f"{len(history)} Run"), unsafe_allow_html=True)

    if sup is None and unsup is None:
        st.markdown(
            '<div class="Sigma-card no-ribbon" style="text-align:center;padding:42px 24px;">'
            '<div class="pc-title" style="font-size:1.2rem;">Belum Ada Hasil Analisis</div>'
            '<p class="pc-desc">Jalankan analisis pada modul <b>Supervised Learning</b> atau <b>Unsupervised Learning</b> untuk menampilkan evaluasi, grafik, dan tombol download CSV di sini.</p>'
            '</div>',
            unsafe_allow_html=True,
        )
        c1, c2, c3 = st.columns(3)
        with c1:
            st.button("Upload Data", use_container_width=True, on_click=go_to, args=(NAV_UPLOAD,))
        with c2:
            st.button("Supervised", type="primary", use_container_width=True, on_click=go_to, args=(NAV_SUP,))
        with c3:
            st.button("Unsupervised", use_container_width=True, on_click=go_to, args=(NAV_UNSUP,))
        return

    tab_sup, tab_unsup, tab_hist = st.tabs(
        [
            f"Supervised {'✓' if sup else ''}",
            f"Unsupervised {'✓' if unsup else ''}",
            f"Riwayat ({len(history)})",
        ]
    )

    with tab_sup:
        if sup is not None:
            render_supervised_result_block(sup, key_prefix="res_sup")
        else:
            st.info("Belum ada hasil Supervised Learning pada sesi ini.")

    with tab_unsup:
        if unsup is not None:
            render_unsupervised_result_block(unsup, key_prefix="res_unsup")
        else:
            st.info("Belum ada hasil Unsupervised Learning pada sesi ini.")

    with tab_hist:
        if history:
            show_df(pd.DataFrame(history[::-1]), use_container_width=True, hide_index=True)
        else:
            st.info("Belum ada riwayat analisis.")


# =========================================================
# MAIN
# =========================================================
def main() -> None:
    init_state()
    inject_Sigma_theme()

    selected_page = render_sidebar()
    render_top_banner()

    if selected_page == NAV_HOME:
        render_home_page()
    elif selected_page == NAV_UPLOAD:
        render_upload_page()
    elif selected_page == NAV_SUP:
        render_supervised_page()
    elif selected_page == NAV_UNSUP:
        render_unsupervised_page()
    elif selected_page == NAV_RESULTS:
        render_results_page()


if __name__ == "__main__":
    main()
