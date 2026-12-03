# Soal uji per anggota

Tiap anggota membuat SATU berkas CSV di folder ini (misalnya `jepri.csv`) berisi 4 soal baru.
Judul kolom (baris pertama), urutan persis:

```
author,question,answer_type,ground_truth,evidence_doc_id,evidence_paragraph,evidence_text
```

- `answer_type`: PERSON, DATE, LOCATION, NUMBER, ORGANIZATION, FACT, atau OTHER.
- `evidence_doc_id` contoh `DOC004`; `evidence_paragraph` urutan paragraf mulai dari 1.
- `evidence_text` harus kutipan persis dari paragraf itu, dan `ground_truth` harus ada di dalamnya
  (angka dalam kata dan angka biasa dianggap setara, misalnya "tiga orang" dan "3 orang").
- Jangan menyalin soal di `data/qa_dev.csv`, termasuk dengan mengubah tanda baca atau huruf besar/kecil.
  Soal yang bukti dan jawabannya sama dengan soal DEV juga ditolak. Jangan mengisi `question_id`.

Setelah 5 berkas terkumpul: `python -m src.merge_questions`. Hasilnya `data/qa_test.csv` dengan kolom tambahan
`evidence_passage_id` (misalnya `DOC001_P04`) yang dapat dibaca evaluator.

Untuk memeriksa berkas soal yang sudah jadi tanpa menulis apa pun: `python -m src.merge_questions --cek data/qa_test.csv`.
Peringatan (misalnya jawaban angka yang setara dengan teks bukti) tidak menggagalkan pemeriksaan, tetapi jawabannya
harus dicocokkan maknanya saat hasil sistem diperiksa.
