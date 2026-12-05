# TP PBA 2026 – Question Answering Bahasa Indonesia

Kelompok kami membandingkan dua cara menjawab pertanyaan bahasa Indonesia dari biografi pahlawan nasional. QA klasik mencari passage dengan TF-IDF lalu mengambil jawaban dari teksnya. RAG mencari passage dengan embedding lalu meminta LLM menjawab berdasarkan bukti itu. Kedua mode sudah bisa dicoba dari terminal.

## Mulai dari sini

Proyek sudah diuji dengan Python 3.12.4. Untuk instalasi pertama, buka Command Prompt (CMD) di folder yang berisi `README.md` dan `src/`. Kalau tanda `(.venv)` sudah muncul, lanjut dari perintah `pip install`.

```bat
python -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r requirements.txt
python -B -m unittest discover -s tests -v
```

CSV olahan sudah ada di `data/processed/`. Kalau perlu membuatnya ulang dari TXT dan metadata, jalankan `python -m src.prepare_data`. Unit test memeriksa data, preprocessing, analisis pertanyaan, retrieval, dan integrasi. Status `expected failure` menandai contoh yang masih menjadi keterbatasan modul.

## Coba QA klasik dan RAG

Saat pertama kali dipakai, proyek mengunduh model NER `cahya/bert-base-indonesian-NER` dan model embedding `intfloat/multilingual-e5-small` sesuai kebutuhan. Untuk menjalankan RAG dengan konfigurasi Groq yang dipakai saat demo, buat file `.env` di folder utama repo.

```dotenv
RAG_PROVIDER=groq
GROQ_MODEL=openai/gpt-oss-120b
GROQ_API_KEY=
```

Isi `GROQ_API_KEY` dengan API key dari akunmu. Git mengabaikan `.env`. Mode RAG perlu internet untuk menghubungi Groq. [Halaman API Keys Groq](https://console.groq.com/keys)

Coba satu pertanyaan DEV yang sama di kedua mode. Hapus opsi `--question` beserta pertanyaannya kalau ingin mengetik langsung di terminal.

```bat
python -m src.main --mode classic --question "Di mana Pangeran Diponegoro membuat markas setelah menyingkir dari Tegalrejo?"
python -m src.main --mode rag --question "Di mana Pangeran Diponegoro membuat markas setelah menyingkir dari Tegalrejo?"
```

Pada demo integrasi, kedua mode menjawab **Gua Selarong** dari `DOC006_P05`. Terminal menampilkan jawaban, kutipan, passage lengkap, dan URL sumber.

## Evaluasi

Pakai 25 soal DEV untuk pengembangan. Evaluasi kelompok memakai 20 pertanyaan yang sama pada kedua mode dari `data/qa_test.csv`. Periksa kolom `classic_correct` dan `rag_correct` berdasarkan jawaban dan bukti, terutama baris dengan catatan `needs_review`. Rekap nilai tersimpan dan ukur peringkat passage bukti dengan perintah berikut. [CSV hasil evaluasi](results/evaluation_test.csv)

```bat
python -m src.evaluate --summarize results/evaluation_test.csv
python -m src.evaluate --retrieval data/qa_test.csv --retriever both
```

Perintah kedua menampilkan Hit@1, Hit@3, dan MRR@3 untuk TF-IDF dan embedding. Kalau perlu menjalankan ulang kedua sistem pada 20 soal final, gunakan nama file keluaran baru, misalnya `python -m src.evaluate --test data/qa_test.csv --out results/evaluation_ulangan.csv`.

Untuk eksperimen DEV milik Farhan, `python -m src.experiment_qp_tfidf` menyimpan hasil tiga passage teratas ke `results/tfidf_dev.csv`. Eksperimen `python -m src.experiment_lemma` memakai cache lema yang sudah tersedia. Pembuatan lema pada teks baru memerlukan Stanza dan model bahasa Indonesia.

## Isi repo dan alur data

```text
data/
  corpus/DOC001.txt … DOC015.txt   Teks 15 tokoh, satu tokoh per file
  sources.csv                      Judul, nama file, tautan revisi, dan lisensi
  qa_dev.csv                       25 pertanyaan untuk pengembangan (DEV001–DEV025)
  qa_test.csv                      20 pertanyaan evaluasi, empat per anggota
  qa_test_template.csv             Format kosong untuk menyusun soal final
  processed/passages.csv           75 passage yang dibaca kedua sistem
  processed/qa_dev.csv             Salinan DEV dengan kolom evidence_passage_id
  README.md                        Asal teks dan cara membaca dataset
  SHA256SUMS                       Acuan tes untuk mendeteksi perubahan pada 15 TXT dan 3 CSV sumber
src/                               Penyiapan data dan modul QA
tests/                             Tes otomatis data dan kode
cache/                             Hasil stemming dan lemmatisasi untuk dipakai ulang
results/                           Hasil eksperimen DEV dan evaluation_test.csv
laporan/                           Laporan dan pembagian kontribusi
```

Mutiara menyusun sendiri paket dataset biografi. Teks biografi dikutip dari kontributor Wikipedia bahasa Indonesia dengan lisensi CC BY-SA 4.0. Tautan revisi tiap artikel ada di metadata. [Asal teks](data/README.md) · [Sumber tiap tokoh](data/sources.csv)

**PBA02.** Di `src/preprocessing.py`, `split_paragraphs()` memisahkan teks pada baris kosong. Satu paragraf menjadi satu passage. Spasi di dalam paragraf, huruf kapital, angka dan tanda baca tetap tersedia untuk NER, RAG dan kutipan. Kalau butuh spasi yang seragam untuk pencarian, pakai `preprocess()` pada salinan teks.

**Contoh.** DEV001 merujuk dokumen `DOC001`, paragraf 4. Penyiapan data membentuk ID `DOC001_P04`, mengecek kutipannya, lalu menyimpan ID itu di DEV olahan. Korpus berisi `passage_id, doc_id, title, text, source`. File yang disebut `corpus.csv` di rencana awal sekarang tersedia sebagai `data/processed/passages.csv`. Kedua retriever bisa membacanya dengan `load_corpus()`.

## Siapa mengerjakan file apa?

Tabel ini menunjukkan tugas dan file yang dipegang tiap anggota. Rincian lengkap ada di bagian 5 rencana kelompok, lalu bagian 8–10 untuk jadwal, laporan, dan evaluasi. [Rencana final lima anggota](TP_PBA_2026_Rencana_Final_5_Anggota.md)

| Anggota | File yang dipegang | Tugas |
| --- | --- | --- |
| **1 - Mutiara** | `data/`, `src/prepare_data.py`, `src/preprocessing.py`, `src/contracts.py`, `src/main.py`, `tests/`, `README.md`, `requirements.txt`, `.gitignore` | Menyiapkan data dan preprocessing, menjaga ID dan kutipan, menyepakati kontrak dengan tim, lalu menghubungkan kedua sistem. Mencoba soal DEV yang sama di kedua mode dan menyiapkan contoh beserta sumbernya untuk laporan. |
| **2 - Farhan** | `src/question_processing.py`, `src/retrieve_tfidf.py` | `analyze_question(question)` mengenali tipe jawaban, kata kunci, dan petunjuk relasi seperti *lahir*. `retrieve_tfidf(question, k=3)` mengurutkan passage dengan TF-IDF dan cosine similarity. Menguji keduanya pada soal DEV. |
| **3 - Khansa** | `src/extract_answer.py`, `src/check_answer.py` | `extract_answer(question, q_info, passages)` memakai NER untuk nama, lokasi, dan organisasi serta regex untuk tanggal dan angka. Memilih jawaban dan kutipannya. `check_answer_type()` juga dipakai generator RAG. |
| **4 - Jepri** | `src/retrieve_dense.py`, `src/evaluate.py` | `retrieve_dense(question, k=3)` memakai embedding multibahasa dan menyimpan vektor korpus untuk dipakai ulang. `evaluate_all(qa_test)` menjalankan kedua sistem pada 20 soal. Hasilnya tersimpan di `results/evaluation_test.csv` untuk diperiksa bersama. |
| **5 - Ammar** | `src/rag_generate.py` | `rag_answer(question, passages, q_info)` menyusun prompt dari pertanyaan dan tiga passage Jepri beserta ID, memanggil model, lalu memeriksa tipe jawaban dan kecocokan kutipan. Hasilnya membedakan bukti kurang, jawaban yang perlu ditinjau, dan galat layanan. |

**Bagian bareng.** Tiap orang menyumbang empat pertanyaan final. Tim memeriksa jawaban kedua sistem dan bukti paragrafnya sebelum memakai akurasi di laporan. Untuk kolaborasi GitHub, kerjakan modul di branch masing-masing, jalankan tes, lalu buka pull request ke `main` untuk ditinjau teman.

**Laporan.** Farhan memegang Bab I–II. Mutiara dan Jepri menyusun Bab III beserta diagram kedua sistem. Semua mengisi Bab IV untuk kodenya sendiri. Jepri, Khansa dan Ammar menyusun Bab V dari hasil nyata. Mutiara mengoordinasikan abstrak, Bab VI, penggabungan `laporan/jawaban.docx` atau PDF, dan catatan kontribusi di `laporan/tanggungjawab.docx`. Migrasi data, kerangka integrasi, dokumentasi proyek dan tes Anggota 1 mendapat bantuan AI. Catat kontribusi serta pustaka yang benar-benar dipakai sesuai arahan dosen.

## Kontrak yang dipakai bersama

Alur PBA14 di `main.py` bisa diikuti dari kiri ke kanan.

- `run_classic(question)` → `analyze_question` → `retrieve_tfidf` → `extract_answer`.
- `run_rag(question)` → `analyze_question` → `retrieve_dense` → `rag_answer`.

Kedua retriever mengembalikan daftar terurut dengan `passage_id, text, score, source`. Kedua mode menghasilkan `question, answer, passage_id, evidence, source, status`, ditambah `passage` dan `note`. Untuk `answered` atau `needs_review`, kutipan harus ada di passage yang dipilih. Untuk `not_found`, jawaban dan rujukannya kosong. Saat evaluasi, Jepri hanya mengirim pertanyaan ke sistem. Jawaban acuan dan bukti berlabel dipakai sesudah prediksi. [Kontrak dan daftar tipe jawaban](src/contracts.py)
