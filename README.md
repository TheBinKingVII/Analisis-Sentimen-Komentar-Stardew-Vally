# Analisis Sentimen Ulasan Stardew Valley di Google Play Store

Proyek ini mengklasifikasikan sentimen ulasan pengguna aplikasi **Stardew Valley** (`com.chucklefish.stardewvalley`) di Google Play Store ke dalam tiga kelas: **positive**, **neutral**, dan **negative**. Ada tiga model yang dibandingkan: satu model deep learning (Bidirectional LSTM) dan dua model machine learning klasik (SVM dan Random Forest dengan fitur TF-IDF).

## Isi Repositori

| File | Keterangan |
|------|------------|
| `Scrapping Stardew Valley.ipynb` | Mengambil ulasan dari Google Play Store dengan `google-play-scraper`, lalu menyimpannya ke CSV |
| `stardewvalley.csv` | Dataset hasil scraping: 23.709 ulasan berbahasa Inggris, satu kolom `Review` |
| `Analisis Sentimen Proyek Pertama Deep Learning.ipynb` | Pipeline utama: pembersihan data, preprocessing, pelabelan, EDA, pelatihan, dan evaluasi model |
| `requirements.txt` | Daftar library Python yang dibutuhkan |

## Hasil

| Model | Fitur | Akurasi (data uji) |
|-------|-------|--------------------|
| **Bidirectional LSTM** | Embedding (Keras Tokenizer) | **92,4%** |
| SVM (kernel linear) | TF-IDF (5.000 fitur) | 91,1% |
| Random Forest (100 pohon) | TF-IDF (5.000 fitur) | 85,5% |

Semua model dievaluasi pada 20% data (4.316 ulasan). BiLSTM memberikan akurasi tertinggi, sementara SVM hampir menyamainya dengan waktu latih yang jauh lebih singkat. Random Forest paling lemah, terutama pada kelas negatif (recall 0,56).

## Alur Kerja

### 1. Pengumpulan Data
Ulasan diambil dengan `reviews_all()` (bahasa `en`, negara `us`, urutan *most relevant*), lalu hanya isi ulasannya yang disimpan ke `stardewvalley.csv`.

### 2. Pembersihan Data
- Menghapus nilai kosong dan duplikat: 23.709 → 21.765 ulasan
- Membuang 100 baris terakhir yang isinya tidak relevan (emoji, teks sangat pendek)

### 3. Preprocessing Teks
1. **Cleaning**: menghapus mention, hashtag, `RT`, URL, angka, dan tanda baca
2. **Case folding**: mengubah semua huruf menjadi huruf kecil
3. **Normalisasi slang**: mengganti singkatan atau slang dengan kata baku memakai kamus slang bahasa Inggris
4. **Lemmatization**: mengubah kata ke bentuk dasar (NLTK WordNet)
5. **Tokenizing**: memecah teks menjadi token
6. **Stopword removal**: menghapus stopword bahasa Inggris (NLTK)
7. Menggabungkan token kembali menjadi kalimat (`text_akhir`)

### 4. Pelabelan
Label dibuat otomatis berdasarkan skor polaritas **TextBlob**:
- polaritas > 0 → `positive`
- polaritas < 0 → `negative`
- polaritas = 0 → `neutral`

Distribusi label: positive 13.454, negative 5.310, neutral 2.813 (total 21.577 setelah baris kosong dibuang).

### 5. Exploratory Data Analysis
- Pie chart dan bar chart distribusi kelas
- Word cloud untuk setiap kelas sentimen
- Distribusi panjang teks
- 20 kata dengan bobot TF-IDF tertinggi

### 6. Pemodelan
- **BiLSTM**: `Embedding(10000, 16)` → `Bidirectional(LSTM(32, dropout=0.5, recurrent_dropout=0.5))` → `Dense(3, softmax)`. Panjang sekuens maksimum 50 token, optimizer Adam, loss categorical cross-entropy, batch size 64, maksimal 20 epoch dengan `EarlyStopping` (patience 2, memantau `val_loss`).
- **SVM**: `SVC(kernel='linear')` dengan fitur TF-IDF.
- **Random Forest**: `RandomForestClassifier(n_estimators=100)` dengan fitur TF-IDF.

Setiap model juga diuji untuk memprediksi teks baru, misalnya `"hate"` atau `"sad"`, yang diklasifikasikan sebagai `negative`.

## Cara Menjalankan

Notebook ini dibuat di **Google Colab**, dan path dataset di dalamnya mengarah ke Google Drive:

```
/content/drive/MyDrive/Colab Notebooks/IDCAMP/DeepLearning/ProyekPertama/stardewvalley.csv
```

### Di Google Colab
1. Unggah `stardewvalley.csv` ke folder Google Drive dengan path di atas, atau ubah path di notebook.
2. Mount Google Drive, lalu jalankan semua sel di `Analisis Sentimen Proyek Pertama Deep Learning.ipynb`.

### Di Komputer Lokal
```bash
pip install -r requirements.txt
pip install google-play-scraper   # hanya jika ingin scraping ulang
```
Lalu ubah path CSV di notebook menjadi `stardewvalley.csv` dan jalankan notebook dengan Jupyter. Data NLTK (`punkt_tab`, `stopwords`, `wordnet`, `omw-1.4`) diunduh otomatis saat sel import dijalankan.

## Teknologi
Python, pandas, NumPy, Matplotlib, Seaborn, WordCloud, NLTK, TextBlob, scikit-learn, TensorFlow/Keras, google-play-scraper.

## Catatan
- Label berasal dari TextBlob, bukan anotasi manual. Jadi akurasi di atas mengukur seberapa baik model meniru pelabelan TextBlob, bukan sentimen yang sebenarnya.
- Datanya tidak seimbang (sekitar 62% positive), jadi metrik per kelas (precision/recall) sebaiknya ikut diperhatikan.
- Di bagian EDA, DataFrame `neutral_sentiments` saat ini memfilter label `negative`, sehingga word cloud "Neutral" sebenarnya menampilkan ulasan negatif.
