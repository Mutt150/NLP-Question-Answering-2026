import csv
import tempfile
import unittest
from pathlib import Path

from src.merge_questions import PART_FIELDS, check_file, main, merge_questions, merge_questions_with_warnings, validate_rows
from src.prepare_data import load_corpus

PASSAGES = load_corpus()
BASE = {  # bukti nyata dari korpus; hanya pertanyaannya yang dibuat berbeda
    "a1": ("Q A1 kapan Taman Siswa didirikan?", "DATE", "3 Juli 1922", "DOC001", "4",
           "Pada 3 Juli 1922, ia akhirnya mendirikan Perguruan Nasional Taman Siswa di Yogyakarta."),
    "a2": ("Q A2 sampai usia berapa Kartini sekolah?", "NUMBER", "12 tahun", "DOC002", "2",
           "Sampai usia 12 tahun, Kartini diperbolehkan bersekolah di Europeesche Lagere School (ELS)."),
    "b1": ("Q B1 di mana Cut Nyak Dhien lahir?", "LOCATION", "Lampadang", "DOC003", "4",
           "Cut Nyak Dhien dilahirkan di Lampadang, wilayah VI Mukim, Aceh Besar."),
    "b2": ("Q B2 siapa ayah Martha?", "PERSON", "Kapitan Paulus Tiahahu", "DOC015", "2",
           "Ia adalah putri dari Kapitan Paulus Tiahahu, seorang pemimpin dari Soa Uluputi."),
}


def write_part(folder, name, keys, edit=None):
    with (Path(folder) / f"{name}.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(PART_FIELDS)
        for key in keys:
            row = list(BASE[key])
            if edit and key in edit:
                row[edit[key][0]] = edit[key][1]
            writer.writerow([name, *row])


def merge(folder, **kwargs):
    return merge_questions(folder, PASSAGES, per_author=2, total=4, **kwargs)


class MergeQuestionsTests(unittest.TestCase):
    def test_gabungan_valid_diberi_id_berurutan(self):
        with tempfile.TemporaryDirectory() as folder:
            write_part(folder, "ani", ["a1", "a2"])
            write_part(folder, "budi", ["b1", "b2"])
            rows = merge(folder)
        self.assertEqual([r["question_id"] for r in rows], ["TEST001", "TEST002", "TEST003", "TEST004"])
        self.assertEqual([r["author"] for r in rows], ["ani", "ani", "budi", "budi"])

    def test_semua_masalah_dilaporkan_sekaligus(self):
        with tempfile.TemporaryDirectory() as folder:
            write_part(folder, "ani", ["a1", "a2"], edit={"a1": (5, "kutipan yang tidak ada di paragraf")})
            write_part(folder, "budi", ["b1"], edit={"b1": (1, "KOTAK")})
            with self.assertRaises(ValueError) as ctx:
                merge(folder)
        message = str(ctx.exception)
        for part in ("evidence_text tidak ditemukan", "answer_type", "budi punya 1 soal", "seharusnya 4"):
            self.assertIn(part, message)

    def test_soal_ganda_dan_salinan_dev_ditolak(self):
        with tempfile.TemporaryDirectory() as folder:
            write_part(folder, "ani", ["a1", "a2"])
            write_part(folder, "budi", ["b1", "a1"], edit={"a1": (0, "Q A1 kapan Taman Siswa didirikan?")})
            with self.assertRaisesRegex(ValueError, "pertanyaan sama"):
                merge(folder)
        with tempfile.TemporaryDirectory() as folder:
            write_part(folder, "ani", ["a1", "a2"])
            write_part(folder, "budi", ["b1", "b2"])
            with self.assertRaisesRegex(ValueError, "soal DEV"):
                merge(folder, dev_questions={"q b1 di mana cut nyak dhien lahir?"})

    def test_jawaban_di_luar_kutipan_dan_kolom_kosong_ditolak(self):
        with tempfile.TemporaryDirectory() as folder:
            write_part(folder, "ani", ["a1", "a2"], edit={"a2": (2, "13 tahun")})
            write_part(folder, "budi", ["b1", "b2"], edit={"b2": (0, "")})
            with self.assertRaises(ValueError) as ctx:
                merge(folder)
        self.assertIn("ground_truth tidak termuat", str(ctx.exception))
        self.assertIn("kolom kosong", str(ctx.exception))

    def test_folder_kosong(self):
        with tempfile.TemporaryDirectory() as folder, self.assertRaisesRegex(ValueError, "Tidak ada berkas"):
            merge(folder)


def row_of(key, author="ani", **edit):
    q, tipe, jawaban, doc, par, bukti = BASE[key]
    row = {"author": author, "question": q, "answer_type": tipe, "ground_truth": jawaban,
           "evidence_doc_id": doc, "evidence_paragraph": par, "evidence_text": bukti}
    row.update(edit)
    return row


class DuplicateAndEvidenceTests(unittest.TestCase):
    def test_soal_dev_tanpa_tanda_tanya_atau_beda_huruf_tetap_terdeteksi(self):
        problems, _ = validate_rows([row_of("b1", question="Q B1 di mana Cut Nyak Dhien lahir?")], PASSAGES,
                                    dev_questions={"q b1 DI MANA cut nyak dhien lahir"})
        self.assertTrue(any("sama dengan soal DEV" in p for p in problems))

    def test_bukti_dan_jawaban_sama_dengan_dev_terdeteksi_walau_redaksi_beda(self):
        dev = [{"question_id": "DEV011", "question": "Dengan kalimat lain sama sekali?", "evidence_doc_id": "DOC003",
                "evidence_paragraph": "4", "ground_truth": "Lampadang"}]
        problems, _ = validate_rows([row_of("b1")], PASSAGES, dev_rows=dev)
        self.assertTrue(any("bukti dan jawabannya sama dengan soal DEV (DEV011)" in p for p in problems))

    def test_bukti_dan_jawaban_sama_antar_soal_uji_terdeteksi(self):
        problems, _ = validate_rows([row_of("b1", "ani"), row_of("b1", "budi", question="Redaksi lain tentang Cut Nyak Dhien?")],
                                    PASSAGES)
        self.assertTrue(any("bukti dan jawabannya sama dengan soal milik ani" in p for p in problems))

    def test_jawaban_angka_setara_menjadi_peringatan_bukan_masalah(self):
        persis = row_of("a1", answer_type="NUMBER", ground_truth="3 orang", evidence_doc_id="DOC007", evidence_paragraph="3",
                        evidence_text="Sebelum pendudukan Jepang pada 1942, peringkat ini hanya dicapai oleh tiga orang Indonesia.")
        kata = row_of("a2", answer_type="NUMBER", ground_truth="8 orang", evidence_doc_id="DOC010", evidence_paragraph="4",
                      evidence_text="sehingga kedelapan anaknya terdiri dari empat orang anak laki-laki dan empat orang perempuan.")
        problems, warnings = validate_rows([persis, kata], PASSAGES)
        self.assertEqual(problems, [])
        self.assertEqual(len(warnings), 2)
        self.assertIn("angka dalam kata", warnings[0])
        self.assertIn("kata penyertanya berbeda", warnings[1])

    def test_jawaban_angka_yang_salah_tetap_masalah(self):
        salah = row_of("a1", answer_type="NUMBER", ground_truth="9 orang", evidence_doc_id="DOC007", evidence_paragraph="3",
                       evidence_text="Sebelum pendudukan Jepang pada 1942, peringkat ini hanya dicapai oleh tiga orang Indonesia.")
        problems, _ = validate_rows([salah], PASSAGES)
        self.assertTrue(any("ground_truth tidak termuat" in p for p in problems))

    def test_hasil_gabungan_memuat_evidence_passage_id_dan_dapat_dibaca_evaluator(self):
        import contextlib
        import io
        from unittest.mock import patch
        from src.evaluate import evaluate_all
        with tempfile.TemporaryDirectory() as folder:
            write_part(folder, "ani", ["a1", "a2"])
            write_part(folder, "budi", ["b1", "b2"])
            out = Path(folder) / "qa_test.csv"
            with contextlib.redirect_stdout(io.StringIO()):
                code = main(["--parts", folder, "--out", str(out), "--per-author", "2", "--total", "4",
                             "--dev", str(Path(folder) / "tidak_ada.csv")])
            self.assertEqual(code, 0)
            with out.open(encoding="utf-8-sig", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(rows[0]["evidence_passage_id"], "DOC001_P04")
            self.assertEqual([r["evidence_passage_id"] for r in rows], ["DOC001_P04", "DOC002_P02", "DOC003_P04", "DOC015_P02"])
            hasil = {"status": "answered", "answer": "x", "passage_id": "DOC001_P04", "evidence": "e", "note": None,
                     "question": "q", "source": "s", "passage": {}}
            with patch("src.main.run_classic", lambda q: hasil), patch("src.main.run_rag", lambda q: hasil):
                self.assertEqual(len(evaluate_all(out)), 4)

    def test_cek_berkas_yang_sudah_ada(self):
        import contextlib
        import io
        fields = ("question_id", "author", "question", "answer_type", "ground_truth", "evidence_doc_id",
                  "evidence_paragraph", "evidence_text")
        with tempfile.TemporaryDirectory() as folder:
            def tulis(nama, rows):
                path = Path(folder) / nama
                with path.open("w", encoding="utf-8-sig", newline="") as handle:
                    writer = csv.writer(handle)
                    writer.writerow(fields)
                    writer.writerows(rows)
                return path
            baris = [(f"TEST00{i}", "ani" if i < 3 else "budi", *BASE[k]) for i, k in enumerate(("a1", "a2", "b1", "b2"), start=1)]
            baris = [(r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]) for r in baris]
            dev = Path(folder) / "qa_dev.csv"
            dev.write_text("question_id,question,answer_type,ground_truth,evidence_doc_id,evidence_paragraph,evidence_text\n"
                           "DEV001,Q B1 di mana Cut Nyak Dhien lahir?,LOCATION,Lampadang,DOC003,4,x\n", encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as err:
                bersih = main(["--cek", str(tulis("ok.csv", baris[:2] + baris[3:])), "--per-author", "99", "--total", "3",
                               "--dev", str(Path(folder) / "tidak_ada.csv")])
                dobel = main(["--cek", str(tulis("dobel.csv", baris)), "--per-author", "2", "--total", "4", "--dev", str(dev)])
            self.assertEqual(bersih, 2)  # jumlah per anggota sengaja salah -> ditolak
            self.assertEqual(dobel, 2)
            self.assertIn("sama dengan soal DEV (DEV001)", err.getvalue())
            masalah, _ = check_file(tulis("ok2.csv", baris), PASSAGES, per_author=2, total=4)
            self.assertEqual(masalah, [])


if __name__ == "__main__":
    unittest.main()
