# Tugas Projek PMS Kel H — SigmaML Studio (Streamlit)

Aplikasi web **Machine Learning** berbasis **Streamlit** dengan tema **SigmaML (Felt Craft & Cloud)** untuk analisis **Supervised Learning** (Klasifikasi & Regresi) dan **Unsupervised Learning** (Clustering & Advanced Clustering) tanpa menulis kode.

## Anggota Kelompok H
1. **Asrowi Nan Syah** (`24031030007`)
2. **Nabila Rahmalia Putri** (`24031030026`)
3. **Faza Faishal Dafi Fadillah** (`24031030039`)
4. **Meiliani Wisudawaty Dorce Ayu Sahoe** (`24031030042`)
5. **Adhelia Larasati** (`24031030046`)

## Spesifikasi & Batasan
- **Format dataset**: CSV (auto-detect delimiter `,` atau `;`)
- **Ukuran file maksimal**: 5 MB (dikonfigurasi di `.streamlit/config.toml` dan validasi kode)
- **Jumlah observasi maksimal**: 5.000 baris
- **Jumlah fitur maksimal**: 30 variabel
- **Eksekusi**: CPU-only (tanpa database, tanpa autentikasi, tanpa backend API terpisah)

## Cara Menjalankan di VS Code
1. Buka folder `tugas projek pms kel H` di **VS Code**.
2. Buka terminal VS Code (`Ctrl + `` `) dan jalankan:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   streamlit run "tugas projek pms kel H.py"
   ```
   *(Atau tekan **F5** di VS Code menggunakan konfigurasi `.vscode/launch.json`.)*

## Deploy Gratis ke Streamlit Community Cloud
1. Unggah isi folder `tugas projek pms kel H` ke repository GitHub publik.
2. Buka [share.streamlit.io](https://share.streamlit.io), hubungkan repository tersebut.
3. Pilih **Main file path**: `tugas projek pms kel H.py`, lalu klik **Deploy**.
