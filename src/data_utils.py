"""Utilitas pembacaan CSV, validasi batasan, profiling dataset, dan sample data."""

from __future__ import annotations

import io
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.datasets import load_iris

from src.config import MAX_COLS, MAX_FILE_BYTES, MAX_FILE_MB, MAX_ROWS

MISSING_VALUES = ["", "NA", "N/A", "na", "n/a", "null", "NULL", "NaN", "nan", "None", "?", "-"]


def _detect_delimiter(text_sample: str) -> str:
    first_line = text_sample.splitlines()[0] if text_sample else ""
    return ";" if first_line.count(";") > first_line.count(",") else ","


def _deduplicate_columns(cols: List[object]) -> List[str]:
    seen: Dict[str, int] = {}
    cleaned: List[str] = []
    for i, raw in enumerate(cols):
        name = str(raw).strip() if raw is not None else ""
        if not name or name.startswith("Unnamed:"):
            name = f"Kolom_{i + 1}"
        count = seen.get(name, 0)
        seen[name] = count + 1
        cleaned.append(name if count == 0 else f"{name}_{count + 1}")
    return cleaned


def load_and_validate_csv(uploaded_file) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Membaca dan memvalidasi file CSV sesuai batasan proyek."""
    if uploaded_file is None:
        raise ValueError("Tidak ada file yang dipilih.")

    file_name = uploaded_file.name
    if not file_name.lower().endswith(".csv"):
        raise ValueError("Format file tidak valid. Harap unggah file berformat .csv.")

    raw_bytes = uploaded_file.getvalue()
    size_bytes = len(raw_bytes)
    if size_bytes == 0:
        raise ValueError("File CSV kosong.")
    if size_bytes > MAX_FILE_BYTES:
        size_mb = size_bytes / (1024 * 1024)
        raise ValueError(
            f"Ukuran file ({size_mb:.2f} MB) melebihi batas maksimal {MAX_FILE_MB} MB."
        )

    decoded = None
    for enc in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            decoded = raw_bytes.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    if decoded is None:
        raise ValueError("Encoding file CSV tidak dapat dibaca (gunakan UTF-8).")

    delimiter = _detect_delimiter(decoded)
    try:
        df = pd.read_csv(
            io.StringIO(decoded),
            sep=delimiter,
            na_values=MISSING_VALUES,
            keep_default_na=True,
        )
    except Exception as exc:
        raise ValueError(f"Gagal memparsing file CSV: {exc}") from exc

    if df.empty or len(df.columns) == 0:
        raise ValueError("Dataset CSV tidak memiliki baris data atau kolom yang valid.")

    if len(df.columns) > MAX_COLS:
        raise ValueError(
            f"Jumlah variabel ({len(df.columns)}) melebihi batas maksimal {MAX_COLS} variabel."
        )

    if len(df) > MAX_ROWS:
        raise ValueError(
            f"Jumlah observasi ({len(df):,}) melebihi batas maksimal {MAX_ROWS:,} baris."
        )

    df.columns = _deduplicate_columns(list(df.columns))
    # Hapus baris yang seluruhnya kosong
    df = df.dropna(how="all").reset_index(drop=True)
    if df.empty:
        raise ValueError("Seluruh baris pada file CSV bernilai kosong.")

    meta = {
        "file_name": file_name,
        "size_bytes": size_bytes,
        "delimiter": delimiter,
        "source": "upload",
    }
    return df, meta


def get_column_types(df: pd.DataFrame) -> Tuple[List[str], List[str]]:
    """Memisahkan nama kolom numerik dan kategorikal."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in df.columns if c not in numeric_cols]
    return numeric_cols, categorical_cols


def build_column_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Membuat tabel ringkasan statistik & missing values per kolom."""
    total_rows = len(df)
    numeric_cols, _ = get_column_types(df)
    rows = []

    for col in df.columns:
        series = df[col]
        missing = int(series.isna().sum())
        missing_pct = (missing / total_rows * 100) if total_rows > 0 else 0.0
        unique = int(series.nunique(dropna=True))

        if col in numeric_cols:
            dtype_label = "Numerik"
            valid = series.dropna()
            if len(valid) > 0:
                summary = (
                    f"Min: {valid.min():.2f} | Mean: {valid.mean():.2f} "
                    f"| Std: {valid.std(ddof=0):.2f} | Max: {valid.max():.2f}"
                )
            else:
                summary = "Seluruh nilai kosong"
        else:
            dtype_label = "Kategorikal"
            vc = series.dropna().astype(str).value_counts()
            summary = f"Modus: {vc.index[0]} ({vc.iloc[0]})" if len(vc) > 0 else "Seluruh nilai kosong"

        rows.append(
            {
                "Nama Variabel": col,
                "Tipe Data": dtype_label,
                "Missing Count": missing,
                "Missing (%)": round(missing_pct, 2),
                "Nilai Unik": unique,
                "Ringkasan Statistik": summary,
            }
        )

    return pd.DataFrame(rows)


def build_sample_dataset(key: str) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Menyediakan 3 dataset contoh opsional untuk uji cepat semua modul."""
    if key == "iris":
        iris = load_iris(as_frame=True)
        df = iris.frame.copy()
        target_map = {i: name for i, name in enumerate(iris.target_names)}
        df["species"] = df["target"].map(target_map)
        df = df.drop(columns=["target"])
        df.columns = ["sepal_length", "sepal_width", "petal_length", "petal_width", "species"]
        meta = {
            "file_name": "sample_iris_klasifikasi.csv",
            "size_bytes": len(df.to_csv(index=False).encode("utf-8")),
            "delimiter": ",",
            "source": "sample",
        }
        return df, meta

    if key == "student_regression":
        rng = np.random.default_rng(108)
        n = 220
        jam_belajar = np.round(1.5 + rng.random(n) * 8.5, 1)
        kehadiran = np.round(62 + rng.random(n) * 38, 1)
        nilai_tugas = np.round(52 + rng.random(n) * 48, 1)
        jam_tidur = np.round(4.8 + rng.random(n) * 4.2, 1)
        latihan_soal = np.round(5 + jam_belajar * 4 + rng.random(n) * 14).astype(int)
        skor = np.clip(
            18
            + 3.3 * jam_belajar
            + 0.21 * kehadiran
            + 0.34 * nilai_tugas
            + 1.15 * jam_tidur
            + 0.24 * latihan_soal
            + rng.normal(0, 3.1, n),
            20,
            100,
        )
        df = pd.DataFrame(
            {
                "jam_belajar": jam_belajar,
                "kehadiran_persen": kehadiran,
                "nilai_tugas": nilai_tugas,
                "jam_tidur": jam_tidur,
                "latihan_soal": latihan_soal,
                "skor_ujian": np.round(skor, 1),
            }
        )
        meta = {
            "file_name": "sample_skor_ujian_regresi.csv",
            "size_bytes": len(df.to_csv(index=False).encode("utf-8")),
            "delimiter": ",",
            "source": "sample",
        }
        return df, meta

    if key == "mall_clustering":
        rng = np.random.default_rng(777)
        specs = [
            (40, (25, 4), (26, 6), (78, 8), (8, 1.8)),
            (45, (42, 8), (55, 8), (50, 7), (5, 1.4)),
            (45, (32, 4), (86, 9), (83, 8), (9, 1.8)),
            (35, (46, 7), (88, 9), (18, 6), (2, 1.0)),
            (35, (45, 9), (25, 6), (21, 7), (2, 1.0)),
        ]
        rows = []
        for count, age_s, inc_s, spend_s, freq_s in specs:
            for _ in range(count):
                age = max(18, int(round(rng.normal(*age_s))))
                inc = max(10.0, round(float(rng.normal(*inc_s)), 1))
                spend = int(np.clip(round(rng.normal(*spend_s)), 1, 99))
                freq = max(1, int(round(rng.normal(*freq_s))))
                tier = "Platinum" if spend > 70 else ("Gold" if spend > 40 else "Silver")
                rows.append(
                    {
                        "usia": age,
                        "pendapatan_juta": inc,
                        "skor_belanja": spend,
                        "frekuensi_kunjungan": freq,
                        "kategori_member": tier,
                    }
                )
        df = pd.DataFrame(rows)
        meta = {
            "file_name": "sample_segmentasi_pelanggan.csv",
            "size_bytes": len(df.to_csv(index=False).encode("utf-8")),
            "delimiter": ",",
            "source": "sample",
        }
        return df, meta

    raise ValueError("Sample dataset tidak ditemukan.")


def df_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Mengonversi DataFrame ke UTF-8 BOM CSV bytes agar rapi dibuka di Excel."""
    return df.to_csv(index=False).encode("utf-8-sig")
