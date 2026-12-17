"""Konfigurasi global, batasan sistem, dan data anggota kelompok SigmaML."""

APP_NAME = "SigmaML"
APP_SUBTITLE = "Kelompok H"
SIDEBAR_SUBTITLE = "Felt Craft ML Studio"
TEAM_NAME = "Kelompok H"
PROJECT_LABEL = "Tugas Projek PMS · Kel H"

# Batasan pengembangan untuk hosting gratis (CPU-only)
MAX_FILE_MB = 5
MAX_FILE_BYTES = MAX_FILE_MB * 1024 * 1024
MAX_ROWS = 5000
MAX_COLS = 30
MAX_HIERARCHICAL_ROWS = 2500

# Anggota kelompok H (Tugas Projek PMS)
TEAM_MEMBERS = [
    {
        "name": "Asrowi Nan Syah",
        "nim": "24031030007",
        "role": "Kelompok H · PMS",
        "initials": "A1",
        "color": "#5ea8df",
    },
    {
        "name": "Nabila Rahmalia Putri",
        "nim": "24031030026",
        "role": "Kelompok H · PMS",
        "initials": "A2",
        "color": "#7fbe47",
    },
    {
        "name": "Faza Faishal Dafi Fadillah",
        "nim": "24031030039",
        "role": "Kelompok H · PMS",
        "initials": "A3",
        "color": "#f3c53d",
    },
    {
        "name": "Meiliani Wisudawaty Dorce Ayu Sahoe",
        "nim": "24031030042",
        "role": "Kelompok H · PMS",
        "initials": "A4",
        "color": "#ef7e7e",
    },
    {
        "name": "Adhelia Larasati",
        "nim": "24031030046",
        "role": "Kelompok H · PMS",
        "initials": "A5",
        "color": "#a786df",
    },
]

# Palet SigmaML untuk grafik Plotly
Sigma_PALETTE = [
    "#5da8e0",  # Sky Blue
    "#7ebd46",  # Meadow Green
    "#ef7e7e",  # Coral Pink
    "#f2be35",  # Sunny Yellow
    "#a786df",  # Lavender Felt
    "#4db8a6",  # Mint Felt
    "#eb9458",  # Peach Felt
    "#d97bb0",  # Rose Felt
    "#7089c8",  # Periwinkle
    "#a8b944",  # Lime Felt
]

NOISE_COLOR = "#8d97a1"