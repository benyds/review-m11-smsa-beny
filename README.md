# review-m11-smsa-beny
# Review Paper dan GitHub: Analisis Sentimen Bahasa Indonesia dengan IndoBERT pada SmSA

**Nama:** Beny Dwi Setyawan  
**NPM:** 1052600008  
**Kelas:** 1PJJMMSI01  
**Mata kuliah:** Implementasi AI – Pertemuan 11

---

## 1. Permasalahan

Ketika komentar pelanggan jumlahnya banyak, tim layanan perlu waktu untuk
membaca satu per satu dan membedakan mana yang berisi pujian, keluhan, atau
sekadar informasi. Analisis sentimen bisa membantu mengelompokkan komentar
sebelum tim meninjau isinya lebih lanjut.

Saya memilih SmSA karena topiknya melanjutkan praktikum M9 dan M10.
Pada praktikum sebelumnya, ulasan dibagi menjadi positif atau negatif.
SmSA juga punya kelas netral, sehingga kalimat seperti “Paket tiba hari
Selasa” tidak harus dianggap sebagai pujian atau keluhan.

**Jenis data:** Teks berbahasa Indonesia.

## 2. Referensi

| Informasi | Keterangan |
|---|---|
| **Judul paper** | IndoNLU: Benchmark and Resources for Evaluating Indonesian Natural Language Understanding |
| **Penulis dan tahun** | Bryan Wilie, Karissa Vincentio, Genta Indra Winata, dkk. (2020) |
| **Konferensi** | AACL-IJCNLP 2020, hlm. 843–857 |
| **DOI / tautan paper** | [10.18653/v1/2020.aacl-main.85](https://doi.org/10.18653/v1/2020.aacl-main.85) |
| **Repositori GitHub** | [IndoNLP/indonlu](https://github.com/IndoNLP/indonlu) |

## 3. Metode

Paper IndoNLU membahas beberapa tugas pemahaman bahasa Indonesia. Dalam
review ini, saya fokus pada penggunaan IndoBERT untuk klasifikasi sentimen
SmSA. IndoBERT sudah dilatih sebelumnya pada korpus bahasa Indonesia.
Model kemudian disesuaikan melalui *fine-tuning* menggunakan komentar dan
ulasan berlabel agar dapat memprediksi satu dari tiga kelas: positif,
negatif, atau netral.

## 4. Alur Proses

1. **Data.** SmSA menyediakan 11.000 contoh latih, 1.260 contoh validasi,
   dan 500 contoh uji.
2. **Pra-pemrosesan.** Tokenizer IndoBERT memecah teks menjadi token dan
   mengubahnya menjadi ID yang bisa diproses model.
3. **Pemodelan.** IndoBERT disesuaikan untuk klasifikasi tiga kelas
   menggunakan data latih. Data validasi digunakan untuk memilih model.
4. **Evaluasi.** Kinerja dinilai pada data uji. *Macro F1* menghitung
   rata-rata F1 dari setiap kelas dengan bobot yang sama. Pada Tabel 5,
   paper melaporkan skor F1 **92,72 pada skala 0–100** untuk varian
   **IndoBERT Large** pada SmSA. Skor tersebut berasal dari paper; hasil
   uji coba saya dijelaskan di Bagian 8.

## 5. Kelebihan

- IndoBERT sudah mempelajari pola bahasa Indonesia sebelum disesuaikan
  untuk tugas sentimen.
- Pembagian data SmSA memungkinkan beberapa model dibandingkan dengan
  data uji yang sama.
- Repositori resmi menyediakan notebook yang memperlihatkan alur dari
  persiapan data hingga prediksi, sehingga langkahnya bisa dipelajari
  dan dicoba kembali.

## 6. Keterbatasan

- Skor F1 keseluruhan belum menunjukkan seberapa konsisten model pada
  kalimat yang mengandung negasi atau sentimen campuran.
- Satu label untuk seluruh komentar belum menjelaskan aspek mana yang
  dipuji atau dikeluhkan. Misalnya, “Barangnya bagus, tapi pengirimannya
  lama” berisi penilaian yang berbeda terhadap produk dan pengiriman.
- Performa pada SmSA belum tentu sama pada komentar dari kanal atau
  jenis produk lain. Model perlu diuji pada data yang mewakili
  penggunaannya sebelum diterapkan.

## 7. Insight

Pada praktikum M10, BiLSTM masih memprediksi “produk tidak buruk” sebagai
negatif. Dari contoh itu, saya belajar bahwa melihat skor keseluruhan saja
belum cukup. Saya juga perlu melihat kalimat mana yang salah diprediksi
dan apakah kesalahan itu berpengaruh pada penggunaan model.

Untuk mini project, saya ingin membandingkan IndoBERT dengan TF-IDF +
Logistic Regression pada pembagian data SmSA yang sama. Sebagai
pemeriksaan awal, saya akan melihat apakah prediksi berubah ketika kata
“tidak” ditambahkan pada pasangan “produknya buruk” dan “produknya tidak
buruk”. Dua contoh itu bisa membantu menemukan pola kesalahan, tetapi
belum cukup untuk menilai kemampuan model menangani negasi secara umum.

## 8. Uji Coba di Google Colab

**Notebook yang dicoba:** [finetune_smsa.ipynb](https://github.com/IndoNLP/indonlu/blob/master/examples/finetune_smsa.ipynb)
dari repositori resmi IndoNLU.

Saya menjalankan notebook dari tahap persiapan sampai *fine-tuning* dan
prediksi pada data uji SmSA. Selama percobaan, saya menemui dua kendala:

1. **Modul `utils` tidak ditemukan.** Sel impor menampilkan
   `ModuleNotFoundError: No module named 'utils'`. Saya menyalin
   repositori IndoNLU ke runtime Colab, menambahkan folder repo ke jalur
   pencarian modul Python, lalu menjalankan ulang sel impor.
2. **PyTorch pada runtime awal tidak mendukung CUDA.** Proses
   *fine-tuning* berhenti di `model.cuda()` dengan pesan
   `AssertionError: Torch not compiled with CUDA enabled`. Saya beralih
   ke runtime GPU, menambahkan pemeriksaan ketersediaan CUDA, lalu
   menjalankan ulang notebook.

Setelah kedua kendala teratasi, *fine-tuning* berjalan dan sel evaluasi
menyelesaikan **16 dari 16 batch**. Notebook menghasilkan **500 prediksi**
dan menyimpannya ke `pred.txt`. Keluaran berisi kolom `index` sebagai
nomor baris dan kolom `label` sebagai prediksi sentimen: `positive`,
`negative`, atau `neutral`.

Angka **100%** pada keluaran menunjukkan bahwa seluruh batch selesai
diproses. Sel tersebut tidak membandingkan prediksi dengan label asli,
sehingga akurasi dan F1-score data uji belum dihitung pada uji coba ini.

100%|██████████| 16/16 [00:03<00:00,  5.22it/s]     index     label
0        0  negative
1        1  negative
2        2  negative
3        3  negative
4        4  negative
..     ...       ...
495    495   neutral
496    496   neutral
497    497   neutral
498    498  positive
499    499  positive

[500 rows x 2 columns]

## 9. Sumber

1. Wilie, B., dkk. (2020). *IndoNLU: Benchmark and Resources for Evaluating
   Indonesian Natural Language Understanding*. AACL-IJCNLP 2020,
   hlm. 843–857. https://doi.org/10.18653/v1/2020.aacl-main.85
2. Repositori resmi IndoNLU: https://github.com/IndoNLP/indonlu
3. Notebook resmi SmSA: https://github.com/IndoNLP/indonlu/blob/master/examples/finetune_smsa.ipynb
