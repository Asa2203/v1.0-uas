# Klasifikasi Penyakit Daun Tomat Menggunakan CNN Berlapis (UAS Deep Learning)

Repositori ini berisi kode, konfigurasi, dan hasil eksperimen perbandingan empat arsitektur jaringan saraf tiruan (*baseline*, *proposed*, *one_conv*, dan *dense_variant*) untuk klasifikasi 4 kelas penyakit daun tomat menggunakan dataset **PlantVillage**.

## Sumber Dataset
- **Dataset:** PlantVillage Dataset (`abdallahalidev/plantvillage-dataset`) diunduh otomatis via `kagglehub`.
- **Kelas yang Digunakan (4 kelas, maksimal 100 citra berwarna per kelas, total 400 citra):**
  1. `Tomato___healthy`
  2. `Tomato___Septoria_leaf_spot`
  3. `Tomato___Tomato_mosaic_virus`
  4. `Tomato___Tomato_Yellow_Leaf_Curl_Virus`
- **Resolusi & Normalisasi:** `64x64` piksel RGB, dinormalisasi ke `[0, 1]` (dibagi `255.0`).
- **Pembagian Data (Stratified, `SEED=42`):**
  - `train`: 240 citra (60/kelas)
  - `val`: 80 citra (20/kelas)
  - `test`: 80 citra (20/kelas)

## Konfigurasi & Reproduksibilitas
- **Random Seed:** `42` (`np.random.default_rng(42)`, `tf.keras.utils.set_random_seed(42)`, `random_state=42`)
- **Hyperparameter:**
  - Epochs: `15`
  - Batch Size: `32`
  - Optimizer: `Adam(learning_rate=0.001)`
  - Loss: `sparse_categorical_crossentropy`

## Cara Menjalankan Ulang Pelatihan dan Evaluasi

1. **Clone repositori ini:**
   ```bash
   git clone [https://github.com/](https://github.com/)<username>/tomato-leaf-cnn-uas.git
   cd tomato-leaf-cnn-uas
