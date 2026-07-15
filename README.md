# IT-Starter-Pack-Classifier 🖥️🔌🖱️

IT-Starter-Pack-Classifier adalah proyek deep learning berbasis visi komputer (Computer Vision) untuk mengklasifikasikan barang-barang perlengkapan IT (Starter Pack) yang sering digunakan sehari-hari, yaitu **Charger**, **Keyboard**, dan **Mouse**. Proyek ini mengimplementasikan model Convolutional Neural Network (CNN) kustom dan menyediakan antarmuka web interaktif menggunakan **FastAPI**.

---

## 🚀 Fitur Utama

- **Klasifikasi Multi-Kelas**: Klasifikasi otomatis untuk mendeteksi barang Charger, Keyboard, dan Mouse.
- **Model CNN Kustom**:
  - **AlexNet Custom**: Modifikasi arsitektur AlexNet klasik untuk pembelajaran klasifikasi gambar berukuran $224 \times 224$.
  - **MiniResNet Custom**: Arsitektur ResNet mini dengan *Residual Block* kustom untuk meningkatkan akurasi validasi.
- **Augmentasi Data**: Teknik pra-pemrosesan gambar otomatis (*random horizontal flip, random rotation, color jitter*) untuk meningkatkan ketahanan model terhadap variasi pencahayaan dan posisi.
- **Antarmuka Web FastAPI**: Aplikasi web sederhana berbasis FastAPI untuk mengunggah gambar dan melihat prediksi klasifikasi secara real-time.
- **Grafik Perbandingan**: Modul untuk melatih kedua arsitektur model dan menghasilkan kurva komparatif Loss & Akurasi secara otomatis.

---

## 📂 Struktur Repositori

```bash
├── ImageClassification/
│   ├── App.py                  # Aplikasi FastAPI (Web Server & Inference)
│   ├── TrainAlexNet.py         # Script pelatihan model AlexNet
│   ├── TrainCustom.py          # Script pelatihan model MiniResNet kustom
│   ├── GenerateGrafik.py       # Script komparasi & pembuat grafik latihan
│   ├── Data/
│   │   └── CustomDataset/      # Folder dataset lokal (Keyboard, Mouse, Charger) - Diabaikan di Git
│   ├── AlexNetCustom.pth       # Hasil bobot latih AlexNet - Diabaikan di Git
│   └── MiniResNetCustom.pth    # Hasil bobot latih MiniResNet - Diabaikan di Git
├── .gitignore                  # File konfigurasi abaikan Git (Dataset & Model besar)
└── README.md                   # Dokumentasi proyek
```

---

## 🛠️ Cara Memulai

### 1. Prasyarat

Pastikan perangkat Anda sudah terinstal Python 3.10 ke atas.

### 2. Instalasi Dependensi

Clone repositori ini, lalu instal pustaka Python yang diperlukan:

```bash
# Clone repositori
git clone https://github.com/venerdidnp/IT-Starter-Pack-Classifier.git
cd IT-Starter-Pack-Classifier

# Buat & aktifkan virtual environment (opsional)
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate

# Instal pustaka utama
pip install torch torchvision fastapi uvicorn pillow matplotlib
```

### 3. Melatih Model

Untuk melatih model MiniResNet kustom Anda sendiri:
```bash
python ImageClassification/TrainCustom.py
```
Untuk melatih AlexNet Custom:
```bash
python ImageClassification/TrainAlexNet.py
```

### 4. Membuat Grafik Komparasi
Untuk membandingkan performa latih kedua model dan melihat kurva grafik evaluasinya:
```bash
python ImageClassification/GenerateGrafik.py
```

### 5. Menjalankan Aplikasi Web (FastAPI)

Jalankan aplikasi web lokal untuk mencoba sistem klasifikasi:
```bash
uvicorn ImageClassification.App:app --reload
```
Buka peramban (browser) Anda dan akses `http://127.0.0.1:8000` untuk mencoba mengunggah gambar charger, keyboard, atau mouse Anda.

---

## 📄 Lisensi
Proyek ini didistribusikan di bawah Lisensi MIT. Bebas digunakan untuk tujuan edukasi dan pengembangan pribadi.
