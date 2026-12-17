"""Tema CSS SigmaML (Felt Craft, Sky Header, Dashed Stitching) sesuai screenshot referensi."""

import streamlit as st


def inject_Sigma_theme() -> None:
    """Menyuntikkan styling SigmaML felt & cloud ke halaman Streamlit."""
    st.markdown(
        """<style>
@import url('https://fonts.googleapis.com/css2?family=Fredoka:wght@500;600;700&family=Nunito:wght@500;600;700;800&display=swap');

:root {
    --sky-top: #6ab3e3;
    --sky-top-dark: #58a1d4;
    --sky-canvas: #bce2f6;
    --meadow-green: #7eb842;
    --meadow-light: #89c44c;
    --sunny-yellow: #fbd954;
    --sunny-dark: #c8961c;
    --coral-pink: #ef7e7e;
    --soft-blue: #5ea6dc;
    --lavender-felt: #a786df;
    --felt-cream: #fffdf7;
    --felt-warm: #faf6ec;
    --stitch-tan: #cbbda2;
    --ink-primary: #314250;
    --ink-secondary: #627382;
}

html, body, .stApp {
    font-family: 'Nunito', 'Segoe UI', system-ui, sans-serif;
    color: var(--ink-primary);
}

/* Sky-blue felt canvas with subtle dotted stitch grain */
.stApp {
    background:
        radial-gradient(circle at 18% 20%, rgba(255, 255, 255, 0.28) 0%, transparent 40%),
        radial-gradient(circle at 84% 18%, rgba(255, 255, 255, 0.24) 0%, transparent 38%),
        radial-gradient(rgba(255, 255, 255, 0.32) 1px, transparent 0),
        radial-gradient(rgba(70, 120, 160, 0.05) 1px, transparent 0),
        linear-gradient(180deg, #b8e0f5 0%, #c6e8f9 60%, #b5def4 100%);
    background-size: auto, auto, 16px 16px, 12px 12px, auto;
    background-position: 0 0, 0 0, 0 0, 6px 6px, 0 0;
}

/* Transparent minimal header bar so sidebar toggle stays accessible */
header[data-testid="stHeader"] {
    background: transparent !important;
    border-bottom: none !important;
}

/* Konten utama: selalu di tengah (sidebar terbuka maupun tertutup) */
[data-testid="stMain"] {
    margin-left: 0 !important;
}

.block-container,
[data-testid="stMainBlockContainer"] {
    padding-top: 1.5rem !important;
    padding-bottom: 3.5rem !important;
    max-width: 1300px !important;
    margin-left: auto !important;
    margin-right: auto !important;
}

/* LEFT MEADOW-GREEN FELT SIDEBAR */
section[data-testid="stSidebar"] {
    background:
        radial-gradient(circle at 20% 15%, rgba(255, 255, 255, 0.14), transparent 45%),
        radial-gradient(rgba(255, 255, 255, 0.14) 1px, transparent 0),
        linear-gradient(180deg, #86c149 0%, #73ad38 100%) !important;
    background-size: auto, 14px 14px, auto;
    border-right: 4px dashed rgba(255, 253, 245, 0.92) !important;
    box-shadow: 5px 0 18px rgba(45, 86, 26, 0.16), inset -4px 0 10px rgba(66, 110, 26, 0.22);
}

/* Lebar tetap HANYA saat sidebar terbuka */
section[data-testid="stSidebar"][aria-expanded="true"] {
    width: 245px !important;
    min-width: 235px !important;
}

/* Saat tertutup: tidak boleh memakan ruang layout sama sekali */
section[data-testid="stSidebar"][aria-expanded="false"] {
    display: none !important;
    width: 0 !important;
    min-width: 0 !important;
    max-width: 0 !important;
    margin: 0 !important;
    padding: 0 !important;
    border: none !important;
    box-shadow: none !important;
}

section[data-testid="stSidebar"] > div:first-child {
    padding-top: 1.8rem !important;
    padding-left: 1rem !important;
    padding-right: 1rem !important;
}

/* Brand directly on meadow-green sidebar (like reference screenshot) */
.sidebar-brand-inline {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 4px 6px 14px;
    margin-bottom: 6px;
}

.sidebar-brand-inline .sb-flower {
    font-size: 1.85rem;
    line-height: 1;
    filter: drop-shadow(0 2px 4px rgba(40, 72, 18, 0.28));
}

.sidebar-brand-inline .sb-title {
    font-family: 'Fredoka', 'Nunito', sans-serif;
    font-size: 1.28rem;
    font-weight: 700;
    color: #ffffff;
    line-height: 1.1;
    text-shadow: 0 2px 3px rgba(45, 82, 18, 0.28);
}

.sidebar-brand-inline .sb-sub {
    font-size: 0.72rem;
    font-weight: 700;
    color: rgba(255, 253, 240, 0.92);
    line-height: 1.2;
}

/* Sidebar radio pills -> Translucent dashed inactive, Sunny Yellow stitched active */
section[data-testid="stSidebar"] div[role="radiogroup"] {
    gap: 10px;
}

section[data-testid="stSidebar"] div[role="radiogroup"] label {
    background: rgba(255, 255, 255, 0.14) !important;
    border: 2px dashed rgba(255, 255, 255, 0.52) !important;
    border-radius: 999px !important;
    padding: 11px 16px !important;
    margin: 0 !important;
    width: 100% !important;
    transition: all 0.16s ease;
    cursor: pointer;
    box-shadow: 0 3px 8px rgba(42, 78, 18, 0.12);
}

section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
    background: rgba(255, 255, 255, 0.28) !important;
    transform: translateX(3px);
}

section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
    background: linear-gradient(180deg, #ffe26a 0%, #f5c63a 100%) !important;
    border: 2px dashed #c89419 !important;
    box-shadow: 0 5px 12px rgba(48, 78, 18, 0.24), inset 0 2px 3px rgba(255, 255, 255, 0.72) !important;
}

section[data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child {
    display: none !important;
}

section[data-testid="stSidebar"] div[role="radiogroup"] label p {
    font-family: 'Fredoka', 'Nunito', sans-serif !important;
    font-size: 0.96rem !important;
    font-weight: 600 !important;
    color: #ffffff !important;
    margin: 0 !important;
    text-shadow: 0 1px 2px rgba(40, 74, 18, 0.26);
}

section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) p {
    color: #3f2e06 !important;
    text-shadow: none !important;
}

/* Bottom cream Dataset Aktif card inside sidebar */
.sidebar-dataset-card {
    background: #fffdf7;
    border: 2px dashed #c8d2a9;
    border-radius: 20px;
    padding: 13px 14px;
    margin-top: 22px;
    box-shadow: 0 6px 14px rgba(42, 78, 20, 0.18), inset 0 2px 3px rgba(255, 255, 255, 0.9);
}

.sdc-head {
    font-size: 0.78rem;
    font-weight: 800;
    color: #3b4f60;
    margin-bottom: 5px;
    display: flex;
    align-items: center;
    gap: 5px;
}

.sdc-name {
    font-family: 'Fredoka', 'Nunito', sans-serif;
    font-size: 0.9rem;
    font-weight: 700;
    color: #cf5672;
    word-break: break-word;
    line-height: 1.25;
}

.sdc-meta {
    font-size: 0.74rem;
    font-weight: 700;
    color: #6b7c8a;
    margin-top: 3px;
}

.sdc-divider {
    border-top: 1.5px dashed #dcd4c0;
    margin: 8px 0 6px;
}

.sdc-stat {
    display: flex;
    justify-content: space-between;
    font-size: 0.75rem;
    font-weight: 700;
    color: #546674;
    padding: 2px 0;
}

/* Headings */
h1, h2, h3, .Sigma-title {
    font-family: 'Fredoka', 'Nunito', sans-serif !important;
    color: var(--ink-primary) !important;
}

/* TOP ROUNDED SKY-BLUE FELT BANNER */
.Sigma-hero-banner {
    background: linear-gradient(180deg, #74bbe8 0%, #61a9db 100%);
    border-radius: 26px;
    padding: 18px 24px 16px;
    margin-bottom: 20px;
    border: 2.5px dashed rgba(255, 253, 245, 0.92);
    box-shadow: 0 9px 20px rgba(45, 92, 130, 0.18), inset 0 2px 4px rgba(255, 255, 255, 0.45);
}

.hero-top-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    flex-wrap: wrap;
}

.hero-brand {
    display: flex;
    align-items: center;
    gap: 12px;
}

.hero-flower {
    font-size: 2.2rem;
    line-height: 1;
    filter: drop-shadow(0 3px 5px rgba(34, 72, 102, 0.22));
}

.hero-brand-name {
    font-family: 'Fredoka', 'Nunito', sans-serif;
    font-size: 1.8rem;
    font-weight: 700;
    color: #ffffff;
    line-height: 1.05;
    text-shadow: 0 2px 4px rgba(38, 78, 112, 0.3);
}

.hero-brand-pill {
    display: inline-block;
    margin-top: 4px;
    padding: 2px 11px;
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.28);
    border: 1px dashed rgba(255, 255, 255, 0.65);
    color: #fffdf7;
    font-size: 0.72rem;
    font-weight: 800;
}

.hero-dataset-pill {
    background: #fffdf7;
    border-radius: 999px;
    padding: 8px 18px;
    border: 2px dashed rgba(162, 194, 218, 0.75);
    box-shadow: 0 4px 10px rgba(38, 78, 112, 0.14), inset 0 2px 3px rgba(255, 255, 255, 0.92);
    font-size: 0.84rem;
    font-weight: 800;
    color: #364957;
}

.hero-badges-row {
    display: flex;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
    margin-top: 14px;
}

.hero-chip {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 6px 15px;
    border-radius: 999px;
    font-family: 'Fredoka', 'Nunito', sans-serif;
    font-size: 0.84rem;
    font-weight: 600;
    box-shadow: 0 4px 9px rgba(35, 70, 98, 0.18), inset 0 2px 2px rgba(255, 255, 255, 0.45);
}

.hero-chip.coral {
    background: linear-gradient(180deg, #f38c8c 0%, #e56f6f 100%);
    color: #ffffff;
    border: 2px dashed rgba(255, 255, 255, 0.82);
}

.hero-chip.sunny {
    background: linear-gradient(180deg, #ffe26a 0%, #f4c63a 100%);
    color: #4a3506;
    border: 2px dashed #c89419;
}

.hero-chip.sky {
    background: linear-gradient(180deg, #62a9de 0%, #488fc6 100%);
    color: #ffffff;
    border: 2px dashed rgba(255, 255, 255, 0.82);
}

/* WHITE CLOUD SECTION HEADER BAR */
.cloud-bar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    background: #fffdf7;
    border-radius: 999px;
    padding: 9px 12px 9px 18px;
    border: 2px dashed rgba(173, 198, 218, 0.65);
    box-shadow: 0 5px 12px rgba(48, 88, 122, 0.11), inset 0 2px 3px rgba(255, 255, 255, 0.95);
    margin-bottom: 14px;
}

.cloud-bar-title {
    font-family: 'Fredoka', 'Nunito', sans-serif;
    font-size: 1.06rem;
    font-weight: 700;
    color: #2f4352;
    display: flex;
    align-items: center;
    gap: 8px;
}

.cloud-bar-right {
    display: inline-flex;
    align-items: center;
    gap: 6px;
}

.cloud-count {
    padding: 3px 12px;
    border-radius: 999px;
    background: #fce068;
    border: 1.5px dashed #d1a123;
    color: #4a3406;
    font-family: 'Fredoka', 'Nunito', sans-serif;
    font-size: 0.78rem;
    font-weight: 700;
}

.cloud-arrow {
    color: #7c96ab;
    font-weight: 800;
    font-size: 0.9rem;
    padding-right: 4px;
}

/* CREAM FELT CARDS WITH LEFT COLORED RIBBON */
.Sigma-card {
    position: relative;
    background: #fffdf7;
    border-radius: 22px;
    padding: 18px 20px 16px 26px;
    border: 2px dashed rgba(196, 186, 166, 0.78);
    box-shadow: 0 7px 16px rgba(48, 88, 122, 0.12), inset 0 2px 4px rgba(255, 255, 255, 0.95);
    margin-bottom: 12px;
}

.Sigma-card::before {
    content: "";
    position: absolute;
    left: 10px;
    top: 14px;
    bottom: 14px;
    width: 6px;
    border-radius: 999px;
    background: #5ea8df;
}

.Sigma-card.ribbon-green::before { background: #7fbe47; }
.Sigma-card.ribbon-coral::before { background: #ef7e7e; }
.Sigma-card.ribbon-yellow::before { background: #f2be35; }
.Sigma-card.ribbon-lav::before { background: #a786df; }
.Sigma-card.no-ribbon { padding-left: 20px; }
.Sigma-card.no-ribbon::before { display: none; }

.pc-title {
    font-family: 'Fredoka', 'Nunito', sans-serif;
    font-size: 1.06rem;
    font-weight: 700;
    color: #2f4352;
    margin-bottom: 6px;
}

.pc-desc {
    font-size: 0.87rem;
    line-height: 1.5;
    color: #5c6e7d;
    margin: 0 0 12px;
}

.pc-foot {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
}

.pc-pill {
    display: inline-block;
    padding: 4px 12px;
    border-radius: 999px;
    font-size: 0.7rem;
    font-weight: 800;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    color: #ffffff;
    box-shadow: 0 2px 5px rgba(0, 0, 0, 0.12);
}

.pc-pill.blue { background: #5ea8df; }
.pc-pill.green { background: #79b842; }
.pc-pill.coral { background: #ef7d7d; }
.pc-pill.yellow { background: #eab92d; color: #4d3606; }
.pc-pill.lav { background: #a786df; }

.pc-flower { font-size: 1.05rem; }

/* ANGGOTA KELOMPOK ROWS */
.member-item {
    display: flex;
    align-items: center;
    gap: 11px;
    padding: 9px 10px;
    border-bottom: 1.5px dashed #e6decb;
}

.member-item:last-child {
    border-bottom: none;
}

.member-circle {
    width: 36px;
    height: 36px;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    font-family: 'Fredoka', 'Nunito', sans-serif;
    font-size: 0.84rem;
    font-weight: 700;
    color: #ffffff;
    border: 2px dashed rgba(255, 255, 255, 0.88);
    box-shadow: 0 3px 6px rgba(40, 68, 92, 0.15);
    flex-shrink: 0;
}

.member-meta {
    flex: 1;
    min-width: 0;
}

.member-full {
    font-size: 0.86rem;
    font-weight: 800;
    color: #2f4352;
    line-height: 1.25;
}

.member-sub {
    font-size: 0.72rem;
    font-weight: 700;
    color: #778998;
}

.member-nim-badge {
    background: #eaf4fc;
    border: 1.5px dashed #9cc8e8;
    color: #2d6692;
    font-size: 0.74rem;
    font-weight: 800;
    padding: 3px 10px;
    border-radius: 999px;
    white-space: nowrap;
}

/* Metrics */
div[data-testid="stMetric"] {
    background: #fffdf7 !important;
    border: 2px dashed #cfc2aa !important;
    border-radius: 18px !important;
    padding: 12px 15px !important;
    box-shadow: 0 5px 12px rgba(48, 88, 122, 0.11), inset 0 2px 3px rgba(255, 255, 255, 0.92) !important;
}

div[data-testid="stMetricLabel"] p {
    font-weight: 800 !important;
    font-size: 0.78rem !important;
    color: #607282 !important;
    text-transform: uppercase;
}

div[data-testid="stMetricValue"] {
    font-family: 'Fredoka', 'Nunito', sans-serif !important;
    color: #2f4352 !important;
}

/* Buttons */
div.stButton > button,
div.stDownloadButton > button {
    border-radius: 999px !important;
    font-family: 'Fredoka', 'Nunito', sans-serif !important;
    font-weight: 600 !important;
    font-size: 0.88rem !important;
    box-shadow: 0 3px 0 rgba(0, 0, 0, 0.08), 0 5px 10px rgba(45, 75, 100, 0.12) !important;
    transition: transform 0.14s ease !important;
}

div.stButton > button[kind="primary"] {
    background: linear-gradient(180deg, #8ec94e 0%, #6ea834 100%) !important;
    color: #ffffff !important;
    border: 2px dashed rgba(255, 255, 255, 0.8) !important;
}

div.stButton > button[kind="secondary"] {
    background: #fffdf7 !important;
    color: #354756 !important;
    border: 2px dashed #c7bca5 !important;
}

div.stDownloadButton > button {
    background: linear-gradient(180deg, #ffe26a 0%, #f1c338 100%) !important;
    color: #4b3507 !important;
    border: 2px dashed #c8961c !important;
}

div.stButton > button:hover,
div.stDownloadButton > button:hover {
    transform: translateY(-2px) !important;
}

/* Uploader, Dataframe, Tabs, Bordered Containers */
div[data-testid="stFileUploader"] {
    background: #fffdf7;
    border: 3px dashed #7fb9e4;
    border-radius: 22px;
    padding: 14px;
}

div[data-testid="stDataFrame"] {
    border: 2px dashed #cfc2aa;
    border-radius: 16px;
    overflow: hidden;
    background: #fffdf7;
}

div[data-baseweb="tab-list"] {
    gap: 8px;
    background: rgba(255, 253, 247, 0.82);
    border: 2px dashed #bdd4e5;
    border-radius: 999px;
    padding: 5px;
}

button[data-baseweb="tab"] {
    border-radius: 999px !important;
    font-family: 'Fredoka', 'Nunito', sans-serif !important;
    font-weight: 600 !important;
}

button[data-baseweb="tab"][aria-selected="true"] {
    background: var(--sunny-yellow) !important;
    color: #4b3507 !important;
    border: 2px dashed #c89419 !important;
}

div[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(255, 253, 247, 0.94);
    border: 2px dashed rgba(196, 186, 166, 0.85) !important;
    border-radius: 22px !important;
    padding: 16px 18px !important;
    box-shadow: 0 7px 16px rgba(48, 88, 122, 0.12), inset 0 2px 4px rgba(255, 255, 255, 0.9);
}

/* PANEL KONFIGURASI / UPLOAD: krem solid supaya tidak menyatu dengan latar biru */
.st-key-cfg_sup,
.st-key-cfg_unsup,
.st-key-upload_box {
    background: #fffdf7 !important;
    border: 2.5px dashed #c9bda3 !important;
    border-radius: 22px !important;
    padding: 20px 22px !important;
    box-shadow: 0 8px 18px rgba(48, 88, 122, 0.18), inset 0 2px 4px rgba(255, 255, 255, 0.95) !important;
}

/* Kotak input di dalam panel: sedikit lebih gelap + garis putus-putus agar kelihatan */
.st-key-cfg_sup div[data-baseweb="select"] > div,
.st-key-cfg_unsup div[data-baseweb="select"] > div,
.st-key-cfg_sup div[data-baseweb="input"] > div,
.st-key-cfg_unsup div[data-baseweb="input"] > div {
    background: #f4eedd !important;
    border: 1.5px dashed #c9bda3 !important;
    border-radius: 14px !important;
}

/* Sigma progress track */
.Sigma-prog-wrap { margin-bottom: 10px; }
.Sigma-prog-head {
    display: flex;
    justify-content: space-between;
    font-size: 0.78rem;
    font-weight: 800;
    color: #3b4a56;
    margin-bottom: 3px;
}
.Sigma-prog-track {
    width: 100%;
    height: 11px;
    border-radius: 999px;
    background: #ece5d5;
    border: 1.5px dashed #cfc5b0;
    padding: 1.5px;
}
.Sigma-prog-fill {
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #74b8ec, #569ad3);
}
.Sigma-prog-fill.green { background: linear-gradient(90deg, #91cb54, #70aa34); }
.Sigma-prog-fill.yellow { background: linear-gradient(90deg, #fde06c, #eab92d); }
.Sigma-prog-fill.coral { background: linear-gradient(90deg, #f39595, #df6a6a); }
</style>""",
        unsafe_allow_html=True,
    )