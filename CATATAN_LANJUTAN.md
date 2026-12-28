# Catatan Lanjutan Eksperimen

## 1. Hal yang Berhasil
- **Reproduksibilitas terjaga:** Dengan mengunci `SEED=42` dan membagi dataset secara stratifikasi (60% train / 20% val / 20% test), seluruh eksperimen empat model berjalan seimbang (60 train, 20 val, 20 test per kelas).
- **Lapisan konvolusi sangat efektif:** Menambahkan 1–2 lapisan `Conv2D` + `MaxPooling2D` meningkatkan `test_accuracy` secara signifikan dari `0.7625` (`baseline`) menjadi `0.8750`–`0.9125`.
- **Efisiensi parameter tercapai:** Model `proposed` (529,700 parameter) mencapai `test_accuracy` tertinggi (`0.9125`) dengan parameter ~49,5% lebih sedikit dibanding `one_conv` (1,049,348 parameter). Sementara `dense_variant` (527,140 parameter) meraih `val_macro_f1` tertinggi (`0.961437`).

## 2. Hal yang Gagal / Kurang Optimal
- **Peringatan `tf.function retracing`:** Pemanggilan `model.predict()` berulang di dalam loop untuk 4 model memicu peringatan TensorFlow retracing (tidak memengaruhi hasil angka, namun sedikit memperlambat evaluasi).
- **Kesalahan dominan pada kelas `Tomato___Septoria_leaf_spot`:** Dari 8 kesalahan pada model terpilih (`dense_variant`), mayoritas berasal dari kelas `Tomato___Septoria_leaf_spot` yang salah diklasifikasikan sebagai `Tomato___Tomato_Yellow_Leaf_Curl_Virus`, `Tomato___Tomato_mosaic_virus`, atau `Tomato___healthy`.
- **Performa `baseline` tanpa konvolusi rendah:** Model `baseline` hanya mencapai `test_accuracy` `0.7625` (`test_macro_f1` `0.7737`) dan `val_loss` masih tinggi (`0.5260` di epoch 15).

## 3. Keterbatasan Penelitian
1. **Ukuran sampel & resolusi rendah:** Hanya menggunakan 100 citra per kelas (total 400 citra) dengan ukuran `64x64` piksel, sehingga bercak halus pada penyakit seperti *Septoria leaf spot* rentan hilang saat *resizing* dan *pooling*.
2. **Tanpa regularisasi & augmentasi:** Tidak menggunakan `Dropout`, `BatchNormalization`, maupun *data augmentation*, sehingga mulai muncul indikasi awal *overfitting* pada epoch akhir.
3. **Evaluasi *single-seed*:** Pengujian hanya dijalankan pada satu nilai `SEED=42` tanpa uji stabilitas lintas *seed* atau validasi silang (*k-fold*).

## 4. Tiga Ide Pengembangan Skripsi
1. **Evaluasi Generalisasi Lapangan & Anti *Data Leakage*:** Menguji arsitektur CNN pada citra daun tomat dengan latar belakang kebun nyata menggunakan *group-based split* (memastikan daun yang sama tidak tersebar di data latih dan uji) serta augmentasi pencahayaan/rotasi.
2. **Optimasi & Kuantisasi Model untuk Perangkat *Edge*:** Membandingkan CNN rancangan sendiri dengan arsitektur *lightweight* (seperti MobileNetV3 atau EfficientNet-Lite) dan mengonversinya ke format **TensorFlow Lite** untuk aplikasi mobile deteksi penyakit tanaman secara *offline*.
3. **Interpretabilitas dengan *Explainable AI* (Grad-CAM):** Mengintegrasikan visualisasi **Grad-CAM** untuk memetakan area daun mana yang paling memengaruhi keputusan model, khususnya untuk membedakan *Septoria leaf spot* dari *mosaic virus* dan *yellow leaf curl virus*.
