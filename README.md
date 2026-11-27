# Deteksi Kendaraan (YOLOv8 + Streamlit)

Isi folder:
- training_deteksi_kendaraan.ipynb -> notebook training (Colab atau VS Code), menghasilkan best.pt
- app.py            -> aplikasi Streamlit
- best.pt           -> bobot model (TIMPA dengan hasil training kelompok kalian)
- requirements.txt  -> dependensi aplikasi
- packages.txt      -> paket sistem untuk Streamlit Cloud

## 1. Training
Buka training_deteksi_kendaraan.ipynb di Google Colab (pilih Runtime > T4 GPU) atau di VS Code.
Panduan lengkap ada di dalam notebook. Hasilnya best.pt.

## 2. Jalankan website lokal
pip install -r requirements.txt
streamlit run app.py

## 3. Deploy (Streamlit Community Cloud)
1. Push folder ini (app.py, best.pt, requirements.txt, packages.txt) ke repo GitHub.
2. share.streamlit.io -> New app -> pilih repo, branch main, file app.py.
3. Advanced settings -> Python 3.11.
4. Isi App URL dengan tema: deteksi-kendaraan  ->  https://deteksi-kendaraan.streamlit.app
