## Cats vs Dog Classification using CNN

LINK DATASET: https://www.kaggle.com/datasets/princelv84/dogsvscats

Notebook ini mengimplementasikan model **Convolutional Neural Network (CNN)** menggunakan **TensorFlow/Keras** untuk klasifikasi biner gambar kucing (`0`) dan anjing (`1`) dengan memanfaatkan **Data Augmentation** dan **Batch Normalization**[cite: 1].

### Ringkasan Alur Kerja
1. **Pengambilan & Ekstraksi Dataset**: Mengunduh dataset `princelv84/dogsvscats` dari Kaggle menggunakan file kredensial `kaggle.json` di lingkungan Google Colab (GPU T4) lalu mengekstraknya ke `/content`[cite: 1].

2. **Pemuatan & Normalisasi Data**: Membagi data latih (`20.000` file, 2 kelas) dan data uji (`5.000` file, 2 kelas) menjadi batch berukuran `32` dengan resolusi gambar `(256, 256)`, kemudian menormalisasi nilai piksel dari `0-255` menjadi `0-1` (`tf.float32`)[cite: 1].

3. **Arsitektur Model CNN**:
   - 3 blok lapisan `Conv2D` (filter `32`, `64`, dan `128`, kernel `(3,3)`, aktivasi `relu`) yang masing-masing diikuti `BatchNormalization` dan `MaxPooling2D` (`pool_size=(2,2)`, `strides=2`)[cite: 1].
   - `Flatten` diikuti lapisan `Dense(128, activation='relu')`, `Dropout(0.1)`, `Dense(64, activation='relu')`, `Dropout(0.1)`, dan lapisan output `Dense(1, activation='sigmoid')`[cite: 1].
   - Total parameter: `14.848.193` (`14.847.745` trainable, `448` non-trainable)[cite: 1].
   
4. **Kompilasi & Pelatihan dengan Data Augmentation**:
   - Dikompilasi dengan optimizer `adam`, loss `binary_crossentropy`, dan metrik `accuracy`[cite: 1].
   - Menerapkan augmentasi data (`RandomFlip("horizontal")`, `RandomRotation(0.1)`, dan `RandomZoom(0.2)`) pada data latih dan melatih model selama `15` epoch dengan `validation_data=test_ds`[cite: 1].
   
5. **Evaluasi & Pengujian**:
   - Memvisualisasikan grafik *accuracy* dan *loss* (data latih vs validasi) menggunakan `matplotlib`[cite: 1].
   - Menguji pembacaan gambar sampel menggunakan `cv2.imread` dan `plt.imshow`[cite: 1].

### Cara Menjalankan
1. Unduh file `kaggle.json` dari pengaturan akun Kaggle, lalu unggah ke sesi Google Colab[cite: 1].
2. Jalankan sel perintah untuk memindahkan `kaggle.json` ke `~/.kaggle/`, mengunduh `dogsvscats.zip`, dan mengekstraknya[cite: 1].
3. Jalankan seluruh sel secara berurutan mulai dari impor library, pembuatan dataset & normalisasi, pembangunan model CNN, pelatihan dengan augmentasi data, hingga plotting dan pengujian gambar[cite: 1].
