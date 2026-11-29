# Audit dan revisi — Kredivo Review Intelligence

## Temuan dari kode awal

| Celah | Perbaikan |
|---|---|
| Overview, Topic Explorer dan analisis input baru memajang tiga summarizer tanpa model pemenang | Benchmark validation memilih satu metode; output produksi hanya metode tersebut. Perbandingan semua metode dipindah ke halaman evaluasi. |
| Tidak ada gold summary pada CSV; ROUGE tidak bisa dihitung tanpa anotasi | Benchmark tanpa referensi tetap berjalan; ROUGE dan character n-gram F1 hanya dihitung jika acuan manusia tersedia. |
| Traceability awal hanya mengecek keberadaan ID | Benchmark mengecek setiap ID terhadap substring kalimat literal di ulasan asal. |
| Redundansi memakai vocabulary yang di-fit ulang untuk setiap ringkasan | Gunakan matriks kandidat yang sama untuk ketiga model. |
| Emoji dapat mendominasi fitur atau menyebabkan duplikasi tekstual lintas split | Emoji umum dipetakan untuk inspeksi; emoji tidak dipakai sebagai fitur topik/TF-IDF. Teks sama dengan variasi emoji digabung sebelum split. |
| Kata negasi dan penanda aspek waktu penting; noise dan reaksi generik belum lengkap | Perluas normalisasi slang, pertahankan negasi, sudah, masih, dan belum; singkirkan URL, email, nomor HP, ID panjang, reaksi tanpa isi, angka saja, serta pujian generik. Tidak memakai stemming agresif. |
| Kalimat generik pada review campuran dapat ikut menjadi ringkasan | Keluarkan kandidat kalimat yang hanya pujian/noise dan kandidat dengan pola kontak/URL; teks asli dipertahankan sebagai bukti. |
| Raw HTML ringkasan berasal dari masukan pengguna | Escape teks sebelum menyisipkan ke card HTML. |
| Kolom profil pengguna, gambar, respons perusahaan dan rationale tidak diperlukan untuk model | Loader hanya membaca kolom teks/ID serta metadata yang diperlukan audit/tampilan. |
| Overview memiliki blok metodologi dan tampilan padat | Hapus blok tersebut; tema terang, hero, kartu KPI, hierarki visual, status data dan halaman evaluasi terpisah. |

## Seleksi model

BERTopic tetap model pembentukan topik, bukan salah satu dari tiga metode extractive summarization. Ketiganya diuji pada topik validation yang sama, maksimum 50 dokumen unik per topik dan budget kalimat yang sama. Kata kunci berasal dari model yang di-fit pada train. Skor proxy = 0.50 × candidate coverage (rata-rata cosine maksimum kandidat terhadap ringkasan) + 0.25 × keyword coverage + 0.25 × (1 − redundancy). Bukti literal 100% adalah syarat lolos. Skor dirata-ratakan antar topik yang memiliki hasil semua metode. Jika validation tidak cukup, tidak ada model produksi. Test dipakai untuk pelaporan, bukan seleksi.

Bobot tersebut adalah keputusan desain awal, bukan bobot yang dibuktikan optimal; hasil sensitif terhadap bobot, budget dan komposisi data. Coverage adalah representasi leksikal, bukan evaluasi semantik. Semua metode memakai jumlah kalimat yang sama, tetapi jumlah token dapat berbeda (TF-IDF ranking cenderung memilih kalimat panjang); compression ratio dilaporkan. Waktu adalah waktu algoritme pada lingkungan pengujian, bukan benchmark latensi end-to-end. Exact evidence tidak membuktikan representasi opini yang adil atau faithfulness kontekstual.

## Hasil aktual benchmark offline (bukan BERTopic)

Kedua CSV (di arsip dan unggahan terpisah) berisi data yang sama setelah parsing: 50.148 baris, 17 kolom. Ada 21.101 kemunculan tambahan teks duplikat persis, 81 baris menjadi kosong setelah normalisasi, 15.236 baris reaksi/pujian/noise non-kosong dan 2.868 baris mengandung token emoji yang dikenal. Setelah deduplikasi kanonik dan filter, 26.630 dokumen informatif unik pada audit sampel. Filter bersifat heuristik; perlu audit false exclusion.

Sampel 910 dokumen unik pada 7 kategori CSV belum tervalidasi: 350 train untuk keyword proxy, 280 validation dan 280 test. Kategori hanya dipakai untuk benchmark offline; tidak masuk pembentukan topik produksi. Hasil dari `outputs/offline_sample_comparison.csv`:

| Metode | Skor validation | Skor test | Coverage kandidat validation | Redundansi validation | Bukti literal |
|---|---:|---:|---:|---:|---:|
| TF-IDF Sentence Ranking | 0.4997 | 0.5237 | 0.1397 | 0.0544 | 100% |
| TextRank + MMR | 0.4913 | 0.4976 | 0.1756 | 0.1123 | 100% |
| TextRank | 0.4812 | 0.4407 | 0.1729 | 0.1354 | 100% |

TF-IDF unggul pada skor gabungan sampel; MMR unggul pada coverage kandidat dan memiliki rasio kompresi yang lebih rendah. Selisih validation kecil dan belum diuji signifikansi. Tidak ada klaim pemenang final sebelum BERTopic dijalankan. Lihat `offline_sample_cases.csv` untuk contoh skor tinggi/rendah.

## Pengujian dan batasan

- 28 tes lulus, 1 skip karena artifact BERTopic belum tersedia. Termasuk regresi bukti literal, normalisasi, pemilihan satu model dan pemisahan validation/test.
- Python berhasil dikompilasi. BERTopic, sentence-transformers, Streamlit dan rouge-score tidak tersedia pada lingkungan revisi. Pipeline BERTopic penuh, rendering interaktif dashboard dan ROUGE aktual belum dapat diuji. Tidak ada angka ROUGE atau human evaluation yang dibuat-buat.
- Penyimpanan BERTopic safetensors dapat memakai cosine-centroid inference yang berbeda dari clustering training (keterbatasan kode awal). Validasi ambang similarity dan kesesuaian inferensi setelah model tersedia tetap diperlukan.
- Perlindungan pola kontak bukan anonimisasi lengkap. CSV asli dan daftar bukti masih dapat memuat data pribadi; jangan publikasikan tanpa izin dan redaksi lebih lanjut.
- Ulasan yang mengandung beberapa isu masih mendapat satu topik; outlier tidak diringkas. Evaluasi lanjutan: audit outlier, koherensi topik, penilaian manusia (groundedness, relevance, coherence, non-redundancy), uji sensitivitas bobot/budget dan split temporal.

## Menjalankan revisi

1. Buka folder proyek pada terminal; gunakan Python 3.11/3.12.
2. `pip install -r requirements.txt` (internet untuk dependensi dan embedding model).
3. `streamlit run app.py` untuk melihat audit awal dan perbandingan sampel. Klik Jalankan Pipeline NLP untuk melatih BERTopic dan memilih satu model; alternatif `python scripts/run_pipeline.py`.
4. Hasil seleksi: `outputs/model_selection.json`, `validation_model_comparison.csv`, `test_model_comparison.csv`, `benchmark_cases.csv`; ringkasan produksi di `summaries.csv`.
5. Untuk ROUGE/character F1, isi template acuan manusia dari contoh test yang ditentukan, jalankan kembali pipeline. Jangan mengisi acuan dengan prediksi model. Penilaian manusia di template terpisah.
6. Ulang benchmark sampel tanpa BERTopic: `python scripts/benchmark_offline_sample.py`. Jalankan tes: `python -m pytest -q`.
