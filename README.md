# Brain Tumor MRI Classification Using CNN and MobileNetV2 with Grad-CAM Explainability

**Ujian Akhir Praktikum (UAP) Machine Learning — Universitas Muhammadiyah Malang**  
**Author:** Natasya Salsabila (`202310370311019`)

---

## 1. Project Description

Tumor otak merupakan salah satu kondisi medis serius yang membutuhkan deteksi dini dan akurat melalui citra *Magnetic Resonance Imaging* (MRI). Interpretasi manual citra MRI membutuhkan waktu dan keahlian khusus, serta rentan terhadap variasi subjektif.

Proyek ini membangun aplikasi web berbasis *Deep Learning* untuk mengklasifikasikan citra MRI otak ke dalam **4 kelas target**:
- **Glioma**
- **Meningioma**
- **Pituitary**
- **Tanpa Tumor (`notumor`)**

Selain melakukan klasifikasi dan membandingkan performa dua arsitektur model (*Custom CNN* dan *MobileNetV2*), aplikasi ini juga mengintegrasikan **Grad-CAM (*Gradient-weighted Class Activation Mapping*)** sebagai *Explainable AI (XAI)* untuk memvisualisasikan area pada citra MRI yang paling memengaruhi keputusan model.

> **Disclaimer:** Proyek ini dibuat untuk keperluan akademik (UAP Machine Learning) dan **bukan alat diagnosis medis**. Hasil prediksi tidak boleh digunakan untuk keputusan klinis.

---

## 2. Dataset

- **Sumber Dataset:** `[Isi link sumber dataset, misalnya link Kaggle Brain Tumor MRI Dataset]`
- **Total Data:** `[Isi jumlah total gambar, misal: 7.023 citra MRI]`
- **Kelas Target (4 Kelas):** `glioma`, `meningioma`, `notumor`, `pituitary`
- **Pembagian Data:** Train / Validation / Test (`[Isi rasio split jika perlu]`)

---

## 3. Features & Web AI UI/UX

Aplikasi dibangun menggunakan **Streamlit** dengan tema **Midnight Indigo** (mendukung mode **Terang / Gelap**) dan fitur:
- **Dashboard:** Ringkasan proyek, arsitektur, dan metrik utama.
- **Dataset:** Eksplorasi distribusi kelas pada split *train*, *validation*, dan *test*.
- **Prediction:** Unggah citra MRI atau pilih contoh, prediksi dengan **MobileNetV2**, **Custom CNN**, atau **Keduanya**, visualisasi probabilitas interaktif, serta **Grad-CAM** (tab *Overlay*, *Heatmap*, *Asli* dengan slider intensitas).
- **Model Comparison:** Perbandingan langsung performa kedua model.
- **Evaluation:** *Confusion matrix*, *F1-score* per kelas, *recall*, serta kurva *loss* & *accuracy*.
- **Error Analysis:** Analisis kasus kesalahan prediksi model.

---

## 4. Installation Steps

Pastikan **Python (>= 3.10)** dan **PDM** sudah terinstal di perangkatmu[cite: 9].

1. **Clone repository ini:**
   ```bash
   git clone [https://github.com/natasyabila/brain-tumor-mri-classification.git](https://github.com/natasyabila/brain-tumor-mri-classification.git)
   cd brain-tumor-mri-classification