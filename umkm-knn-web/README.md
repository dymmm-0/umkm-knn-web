# Sistem Klasifikasi Pelayanan Publik Dinas UMKM (KNN)

Web aplikasi untuk mengklasifikasikan kualitas pelayanan publik menggunakan metode K-Nearest Neighbors (KNN).

## Cara Menjalankan

1. Install dependencies:
```
pip install -r requirements.txt
```

2. Jalankan aplikasi:
```
python app.py
```

3. Buka browser di: http://127.0.0.1:5000

4. Upload file Excel SKM dan klik "Lanjut Proses"

## Fitur
- Upload file CSV/XLSX
- Preprocessing data (normalisasi Min-Max)
- Klasifikasi KNN (K=5)
- Split data 80:20 untuk training/testing
- Evaluasi akurasi dan confusion matrix
- Rekap hasil klasifikasi

## Catatan
- File Excel harus berisi kolom-kolom pertanyaan SKM
- Sistem otomatis membuat label kelas berdasarkan rata-rata skor
- Kelas: Kurang (1-2), Cukup (2-3), Baik (3-4)
