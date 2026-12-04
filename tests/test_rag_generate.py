from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
import urllib.error
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

from src.contracts import Answer, QuestionInfo, RetrievedPassage, UnavailableError
from src.experiment_rag_dev import main as experiment_main, run_dev_experiment
from src.main import _attach_passage, run_rag
from src.rag_generate import (
    _load_dotenv,
    _post_json,
    _split_sentences_preserve,
    build_prompt,
    call_llm,
    parse_llm_response,
    rag_answer,
)

PASSAGES: list[RetrievedPassage] = [
    {
        "passage_id": "DOC001_P04",
        "text": "Pada 3 Juli 1922, ia akhirnya mendirikan Perguruan Nasional Taman Siswa di Yogyakarta.",
        "score": 0.85,
        "source": "https://id.wikipedia.org/wiki/Ki_Hadjar_Dewantara",
    },
    {
        "passage_id": "DOC015_P02",
        "text": "Ia adalah putri dari Kapitan Paulus Tiahahu, seorang pemimpin dari Soa Uluputi.",
        "score": 0.42,
        "source": "https://id.wikipedia.org/wiki/Martha_Christina_Tiahahu",
    },
]

Q_DATE: QuestionInfo = {
    "answer_type": "DATE",
    "keywords": ["ki", "hadjar", "dewantara", "taman", "siswa"],
    "relation_cues": ["diri"],
}


class RagPromptAndConfigTests(unittest.TestCase):
    def test_build_prompt_memuat_pertanyaan_tipe_relasi_dan_semua_passage(self):
        prompt = build_prompt("Kapan Taman Siswa didirikan?", PASSAGES, Q_DATE)
        self.assertIn("Kapan Taman Siswa didirikan?", prompt)
        self.assertIn("DATE", prompt)
        self.assertIn("diri", prompt)
        for p in PASSAGES:
            self.assertIn(p["passage_id"], prompt)
            self.assertIn(p["text"], prompt)

    def test_call_llm_menolak_jika_konfigurasi_kosong(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            missing_env = Path(tmpdir) / ".env"
            clean_env = {
                k: v for k, v in os.environ.items()
                if k not in ("RAG_PROVIDER", "GEMINI_API_KEY", "GROQ_API_KEY", "OPENAI_API_KEY", "OLLAMA_MODEL")
            }
            with (
                patch.dict(os.environ, clean_env, clear=True),
                patch("src.rag_generate._ENV_PATH", missing_env),
            ):
                with self.assertRaises(UnavailableError):
                    call_llm("tes")

    def test_load_dotenv_membaca_file_env(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            env_file = Path(tmpdir) / ".env"
            env_file.write_text('# komentar\nGEMINI_API_KEY="rahasia-123"\nRAG_MODEL=gemini-2.5-flash\n', encoding="utf-8")
            loaded = _load_dotenv(env_file)
            self.assertEqual(loaded["GEMINI_API_KEY"], "rahasia-123")
            self.assertEqual(loaded["RAG_MODEL"], "gemini-2.5-flash")

    def test_build_prompt_tidak_membocorkan_contoh_jawaban_dev(self):
        prompt = build_prompt("Kapan tokoh itu lahir?", PASSAGES[:1], Q_DATE)
        for leaked in ("3 Juli 1922", "12 tahun", "Kapitan Paulus Tiahahu", "8 orang", "Bung Tomo", "Sutomo"):
            self.assertNotIn(leaked, prompt.replace(PASSAGES[0]["text"], ""))
        self.assertIn("entitas atau frasa inti", prompt)
        self.assertIn("satuan", prompt)

    def test_parse_llm_response_code_fence_dan_error(self):
        fenced = '```json\n{"found": true, "answer": "3 Juli 1922", "passage_id": "DOC001_P04", "evidence": "Pada 3 Juli 1922"}\n```'
        self.assertEqual(parse_llm_response(fenced)["answer"], "3 Juli 1922")
        for invalid in (
            "bukan json sama sekali",
            "{}",
            '{"found": true}',
            '{"found": "ya", "answer": "x", "passage_id": "p", "evidence": "e"}',
            '{"found": true, "answer": null, "passage_id": "DOC001_P04", "evidence": "Pada 3 Juli 1922"}',
            '{"found": true, "answer": "   ", "passage_id": "DOC001_P04", "evidence": "Pada 3 Juli 1922"}',
        ):
            with self.subTest(invalid=invalid), self.assertRaises(UnavailableError):
                parse_llm_response(invalid)

    def test_call_llm_memprioritaskan_gemini_model_di_atas_rag_model(self):
        fake_env = {
            "RAG_PROVIDER": "gemini",
            "GEMINI_API_KEY": "gm-test-key",
            "GEMINI_MODEL": "gemini-2.5-flash",
            "RAG_MODEL": "openai/gpt-oss-120b",
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            missing_env = Path(tmpdir) / ".env"
            with (
                patch.dict(os.environ, fake_env, clear=True),
                patch("src.rag_generate._ENV_PATH", missing_env),
                patch(
                    "src.rag_generate._post_json",
                    return_value={"candidates": [{"content": {"parts": [{"text": '{"found": false}'}]}}]},
                ) as mock_post,
            ):
                reply = call_llm("tes gemini")
        self.assertEqual(reply, '{"found": false}')
        called_url = mock_post.call_args[0][0]
        self.assertIn("models/gemini-2.5-flash:generateContent", called_url)


class RagAnswerTests(unittest.TestCase):
    def test_happy_path_answered_dan_lolos_kontrak(self):
        payload = json.dumps({
            "found": True,
            "answer": "3 Juli 1922",
            "passage_id": "DOC001_P04",
            "evidence": "Pada 3 Juli 1922, ia akhirnya mendirikan Perguruan Nasional Taman Siswa di Yogyakarta.",
            "reason": None,
        })
        result = rag_answer(
            "Kapan Ki Hadjar Dewantara mendirikan Taman Siswa?",
            PASSAGES,
            Q_DATE,
            llm_caller=lambda _prompt: payload,
        )
        self.assertTrue(Answer.__required_keys__ <= result.keys())
        self.assertEqual(result["status"], "answered")
        self.assertEqual(result["answer"], "3 Juli 1922")
        self.assertEqual(result["passage_id"], "DOC001_P04")
        self.assertIsNone(result["note"])
        attached = _attach_passage("Kapan Ki Hadjar Dewantara mendirikan Taman Siswa?", result, PASSAGES)
        self.assertEqual(attached["source"], PASSAGES[0]["source"])

    def test_passage_kosong_mengembalikan_not_found_tanpa_memanggil_llm(self):
        called = False

        def fail_if_called(_prompt: str) -> str:
            nonlocal called
            called = True
            return "{}"

        result = rag_answer("Siapa ayah Kartini?", [], Q_DATE, llm_caller=fail_if_called)
        self.assertFalse(called)
        self.assertEqual(result["status"], "not_found")
        self.assertIsNone(result["answer"])
        self.assertIsNone(result["passage_id"])
        self.assertIsNone(result["evidence"])
        attached = _attach_passage("Siapa ayah Kartini?", result, [])
        self.assertIsNone(attached["passage"])

    def test_llm_menyatakan_tidak_ditemukan(self):
        for body in (
            json.dumps({"found": False, "answer": None, "passage_id": None, "evidence": None, "reason": "Tidak disebut."}),
            json.dumps({"found": True, "answer": "Jawaban tidak ditemukan", "passage_id": "DOC001_P04", "evidence": "Pada 3 Juli 1922"}),
        ):
            with self.subTest(body=body):
                result = rag_answer("Di mana ia wafat?", PASSAGES, Q_DATE, llm_caller=lambda _p, b=body: b)
                self.assertEqual(result["status"], "not_found")
                self.assertIsNone(result["answer"])
                self.assertIsNone(result["passage_id"])
                self.assertIsNone(result["evidence"])
                _attach_passage("Di mana ia wafat?", result, PASSAGES)

    def test_halusinasi_passage_atau_kutipan_ditolak_aman(self):
        bad_id = json.dumps({
            "found": True,
            "answer": "3 Juli 1922",
            "passage_id": "DOC999_P99",
            "evidence": "Kalimat karangan bebas.",
        })
        result = rag_answer("Kapan?", PASSAGES, Q_DATE, llm_caller=lambda _p: bad_id)
        self.assertEqual(result["status"], "not_found")
        _attach_passage("Kapan?", result, PASSAGES)

    def test_kutipan_tidak_persis_tetapi_jawaban_ada_di_kalimat_jadi_needs_review(self):
        paraphrased_quote = json.dumps({
            "found": True,
            "answer": "3 Juli 1922",
            "passage_id": "DOC001_P04",
            "evidence": "Didirikan pada 3 Juli 1922 oleh beliau.",
        })
        result = rag_answer("Kapan?", PASSAGES, Q_DATE, llm_caller=lambda _p: paraphrased_quote)
        self.assertEqual(result["status"], "needs_review")
        self.assertEqual(result["evidence"], PASSAGES[0]["text"])
        self.assertIn("ditinjau", result["note"] or "")
        _attach_passage("Kapan?", result, PASSAGES)

    def test_ketidaksesuaian_tipe_menjadi_needs_review(self):
        wrong_type_payload = json.dumps({
            "found": True,
            "answer": "Yogyakarta",
            "passage_id": "DOC001_P04",
            "evidence": PASSAGES[0]["text"],
        })
        result = rag_answer("Kapan?", PASSAGES, Q_DATE, llm_caller=lambda _p: wrong_type_payload)
        self.assertEqual(result["status"], "needs_review")
        self.assertIn("DATE", result["note"] or "")

        # Simulasikan modul Orang 3 sudah diimplementasikan dan mengembalikan False / None
        for verdict in (False, None):
            with (
                self.subTest(verdict=verdict),
                patch("src.check_answer.check_answer_type", return_value=verdict),
            ):
                checked = rag_answer("Kapan?", PASSAGES, Q_DATE, llm_caller=lambda _p: wrong_type_payload)
                self.assertEqual(checked["status"], "needs_review")

    def test_kegagalan_llm_dan_json_kosong_meneruskan_unavailable_error(self):
        def broken_llm(_prompt: str) -> str:
            raise UnavailableError("API timeout")

        with self.assertRaises(UnavailableError):
            rag_answer("Kapan?", PASSAGES, Q_DATE, llm_caller=broken_llm)
        for bad_json in (
            "{}",
            json.dumps({"found": True, "answer": None, "passage_id": "DOC001_P04", "evidence": PASSAGES[0]["text"]}),
            json.dumps({"found": True, "answer": "", "passage_id": "DOC001_P04", "evidence": PASSAGES[0]["text"]}),
        ):
            with self.subTest(bad_json=bad_json), self.assertRaises(UnavailableError):
                rag_answer("Kapan?", PASSAGES, Q_DATE, llm_caller=lambda _p, b=bad_json: b)

    def test_tanggal_atau_angka_beda_dengan_bukti_jadi_needs_review(self):
        # Kasus uji dari review tim: jawaban "3 Juli 2001" vs bukti "3 Juli 1922"
        wrong_year_payload = json.dumps({
            "found": True,
            "answer": "3 Juli 2001",
            "passage_id": "DOC001_P04",
            "evidence": PASSAGES[0]["text"],
        })
        result = rag_answer("Kapan Taman Siswa didirikan?", PASSAGES, Q_DATE, llm_caller=lambda _p: wrong_year_payload)
        self.assertEqual(result["status"], "needs_review")
        self.assertIn("Angka atau tanggal", result["note"] or "")
        _attach_passage("Kapan Taman Siswa didirikan?", result, PASSAGES)

        wrong_month_payload = json.dumps({
            "found": True,
            "answer": "3 Agustus 1922",
            "passage_id": "DOC001_P04",
            "evidence": PASSAGES[0]["text"],
        })
        result_month = rag_answer("Kapan Taman Siswa didirikan?", PASSAGES, Q_DATE, llm_caller=lambda _p: wrong_month_payload)
        self.assertEqual(result_month["status"], "needs_review")
        self.assertIn("Angka atau tanggal", result_month["note"] or "")

        num_info: QuestionInfo = {"answer_type": "NUMBER", "keywords": ["usia"], "relation_cues": []}
        num_passage: RetrievedPassage = {
            "passage_id": "DOC002_P02",
            "text": "Sampai usia 12 tahun, Kartini diperbolehkan bersekolah di Europeesche Lagere School (ELS).",
            "score": 0.9,
            "source": "https://id.wikipedia.org/wiki/R.A._Kartini",
        }
        wrong_num_payload = json.dumps({
            "found": True,
            "answer": "15 tahun",
            "passage_id": "DOC002_P02",
            "evidence": num_passage["text"],
        })
        result_num = rag_answer("Sampai usia berapa?", [num_passage], num_info, llm_caller=lambda _p: wrong_num_payload)
        self.assertEqual(result_num["status"], "needs_review")
        self.assertIn("Angka atau tanggal", result_num["note"] or "")

        mixed_unit_passage: RetrievedPassage = {
            "passage_id": "DOC002_P02",
            "text": (
                "Kartini adalah anak ke-5 dari 11 bersaudara kandung dan tiri. "
                "Sampai usia 12 tahun, Kartini diperbolehkan bersekolah di Europeesche Lagere School (ELS)."
            ),
            "score": 0.9,
            "source": "https://id.wikipedia.org/wiki/R.A._Kartini",
        }
        mixed_unit_payload = json.dumps({
            "found": True,
            "answer": "5 tahun",
            "passage_id": "DOC002_P02",
            "evidence": mixed_unit_passage["text"],
        })
        result_mixed_unit = rag_answer(
            "Sampai usia berapa?", [mixed_unit_passage], num_info, llm_caller=lambda _p: mixed_unit_payload
        )
        self.assertEqual(result_mixed_unit["status"], "needs_review")
        self.assertIn("Angka atau tanggal", result_mixed_unit["note"] or "")

        valid_unit_payload = json.dumps({
            "found": True,
            "answer": "12 tahun",
            "passage_id": "DOC002_P02",
            "evidence": mixed_unit_passage["text"],
        })
        result_valid_unit = rag_answer(
            "Sampai usia berapa?", [mixed_unit_passage], num_info, llm_caller=lambda _p: valid_unit_payload
        )
        self.assertEqual(result_valid_unit["status"], "answered")

        # Kasus simulasi DEV013: bukti "8 Juni 1783 – 16 Desember 1817", jawaban "8 Desember 1783"
        pattimura_passage: RetrievedPassage = {
            "passage_id": "DOC008_P01",
            "text": "Thomas Matulessy (8 Juni 1783 – 16 Desember 1817), yang bergelar Kapitan Pattimura.",
            "score": 0.9,
            "source": "https://id.wikipedia.org/wiki/Pattimura",
        }
        mixed_date_payload = json.dumps({
            "found": True,
            "answer": "8 Desember 1783",
            "passage_id": "DOC008_P01",
            "evidence": "8 Juni 1783 – 16 Desember 1817",
        })
        result_mixed = rag_answer("Kapan?", [pattimura_passage], Q_DATE, llm_caller=lambda _p: mixed_date_payload)
        self.assertEqual(result_mixed["status"], "needs_review")
        self.assertIn("Angka atau tanggal", result_mixed["note"] or "")

        valid_date_payload = json.dumps({
            "found": True,
            "answer": "8 Juni 1783",
            "passage_id": "DOC008_P01",
            "evidence": "8 Juni 1783 – 16 Desember 1817",
        })
        result_valid = rag_answer("Kapan?", [pattimura_passage], Q_DATE, llm_caller=lambda _p: valid_date_payload)
        self.assertEqual(result_valid["status"], "answered")

    def test_jawaban_tidak_didukung_kutipan_terpilih_jadi_needs_review(self):
        # Kasus simulasi DEV012: passage memuat Gua Selarong, tetapi kutipan yang dipilih hanya bahas dukungan rakyat
        loc_info: QuestionInfo = {"answer_type": "LOCATION", "keywords": ["markas"], "relation_cues": []}
        diponegoro_passage: RetrievedPassage = {
            "passage_id": "DOC006_P05",
            "text": (
                "Keputusan dan sikap Pangeran Diponegoro yang menentang Hindia Belanda secara terbuka "
                "kemudian mendapat dukungan dan simpati dari rakyat. Atas saran dari sang paman, yakni "
                "GPH Mangkubumi, Pangeran Diponegoro menyingkir dari Tegalrejo dan membuat markas di Gua Selarong."
            ),
            "score": 0.9,
            "source": "https://id.wikipedia.org/wiki/Pangeran_Diponegoro",
        }
        weak_quote_payload = json.dumps({
            "found": True,
            "answer": "Gua Selarong",
            "passage_id": "DOC006_P05",
            "evidence": (
                "Keputusan dan sikap Pangeran Diponegoro yang menentang Hindia Belanda secara terbuka "
                "kemudian mendapat dukungan dan simpati dari rakyat."
            ),
        })
        result = rag_answer(
            "Di mana Pangeran Diponegoro membuat markas?",
            [diponegoro_passage],
            loc_info,
            llm_caller=lambda _p: weak_quote_payload,
        )
        self.assertEqual(result["status"], "needs_review")
        self.assertIn("kutipan bukti", result["note"] or "")
        _attach_passage("Di mana Pangeran Diponegoro membuat markas?", result, [diponegoro_passage])

        # Kasus umum tipe lain (PERSON): mencampur dua entitas di kutipan yang sama
        person_info: QuestionInfo = {"answer_type": "PERSON", "keywords": ["ibu"], "relation_cues": ["ibu"]}
        person_passage: RetrievedPassage = {
            "passage_id": "DOC005_P04",
            "text": "Ia adalah anak dari Raden Soekemi Sosrodihardjo dan Ida Ayu Nyoman Rai.",
            "score": 0.9,
            "source": "https://id.wikipedia.org/wiki/Soekarno",
        }
        mixed_person_payload = json.dumps({
            "found": True,
            "answer": "Raden Nyoman Rai",
            "passage_id": "DOC005_P04",
            "evidence": person_passage["text"],
        })
        result_person_mix = rag_answer("Siapa ibu Soekarno?", [person_passage], person_info, llm_caller=lambda _p: mixed_person_payload)
        self.assertEqual(result_person_mix["status"], "needs_review")
        self.assertIn("kutipan bukti", result_person_mix["note"] or "")

        valid_person_payload = json.dumps({
            "found": True,
            "answer": "Ida Ayu Nyoman Rai",
            "passage_id": "DOC005_P04",
            "evidence": person_passage["text"],
        })
        result_person_ok = rag_answer("Siapa ibu Soekarno?", [person_passage], person_info, llm_caller=lambda _p: valid_person_payload)
        self.assertEqual(result_person_ok["status"], "answered")

    def test_integrasi_end_to_end_run_rag(self):
        payload = json.dumps({
            "found": True,
            "answer": "Kapitan Paulus Tiahahu",
            "passage_id": "DOC015_P02",
            "evidence": "Ia adalah putri dari Kapitan Paulus Tiahahu, seorang pemimpin dari Soa Uluputi.",
        })
        with (
            patch("src.retrieve_dense.retrieve_dense", return_value=PASSAGES),
            patch("src.rag_generate.call_llm", return_value=payload),
        ):
            result = run_rag("Siapa ayah Martha Christina Tiahahu?")
        self.assertEqual(result["status"], "answered")
        self.assertEqual(result["answer"], "Kapitan Paulus Tiahahu")
        self.assertEqual(result["passage_id"], "DOC015_P02")
        self.assertEqual(result["source"], PASSAGES[1]["source"])

    def test_split_sentences_preserve_menjaga_singkatan_dan_inisial(self):
        text = (
            "Drs. Mohammad Hatta lahir di Bukittinggi. "
            "R. A. Kartini menulis surat kepada Dr. C.W. Janssen di Belanda."
        )
        sentences = _split_sentences_preserve(text)
        self.assertEqual(
            sentences,
            [
                "Drs. Mohammad Hatta lahir di Bukittinggi.",
                "R. A. Kartini menulis surat kepada Dr. C.W. Janssen di Belanda.",
            ],
        )
        for sentence in sentences:
            self.assertIn(sentence, text)

    def test_fact_dari_check_answer_none_menjadi_needs_review(self):
        fact_info: QuestionInfo = {
            "answer_type": "FACT",
            "keywords": ["perjanjian", "sultan", "hasanuddin"],
            "relation_cues": [],
        }
        fact_passage: RetrievedPassage = {
            "passage_id": "DOC014_P06",
            "text": "Sultan Hasanuddin menandatangani Perjanjian Bungaya pada tanggal 18 November 1667 di Bungaya.",
            "score": 0.9,
            "source": "https://id.wikipedia.org/wiki/Sultan_Hasanuddin",
        }
        payload = json.dumps({
            "found": True,
            "answer": "Perjanjian Bungaya",
            "passage_id": "DOC014_P06",
            "evidence": fact_passage["text"],
        })
        with patch("src.check_answer.check_answer_type", return_value=None):
            result = rag_answer(
                "Perjanjian apa yang ditandatangani Sultan Hasanuddin?",
                [fact_passage],
                fact_info,
                llm_caller=lambda _p: payload,
            )
        self.assertEqual(result["status"], "needs_review")
        self.assertIn("FACT", result["note"] or "")
        attached = _attach_passage("Perjanjian apa yang ditandatangani Sultan Hasanuddin?", result, [fact_passage])
        self.assertEqual(attached["answer"], "Perjanjian Bungaya")


class ExperimentRagDevTests(unittest.TestCase):
    def test_experiment_memakai_retrieve_dense_tanpa_fallback_tfidf_dan_catat_model(self):
        payload = json.dumps({
            "found": True,
            "answer": "3 Juli 1922",
            "passage_id": "DOC001_P04",
            "evidence": PASSAGES[0]["text"],
        })
        with tempfile.TemporaryDirectory() as tmpdir:
            out_csv = Path(tmpdir) / "rag_dev.csv"
            with (
                patch("src.experiment_rag_dev._retrieve_dense", return_value=PASSAGES) as mock_dense,
                patch("src.experiment_rag_dev.get_active_model", return_value=("groq", "openai/gpt-oss-120b")),
                patch("src.rag_generate.call_llm", return_value=payload),
            ):
                results = run_dev_experiment(limit=1, out_path=out_csv)
            self.assertEqual(len(results), 1)
            self.assertEqual(results[0]["status"], "answered")
            self.assertEqual(results[0]["rag_answer"], "3 Juli 1922")
            self.assertEqual(results[0]["model"], "groq:openai/gpt-oss-120b")
            self.assertNotIn("retriever", results[0])
            self.assertTrue(out_csv.is_file())
            self.assertIn("groq:openai/gpt-oss-120b", out_csv.read_text(encoding="utf-8-sig"))
            mock_dense.assert_called_once()

    def test_experiment_melindungi_file_lama_kecuali_dengan_force(self):
        payload = json.dumps({
            "found": True,
            "answer": "3 Juli 1922",
            "passage_id": "DOC001_P04",
            "evidence": PASSAGES[0]["text"],
        })
        with tempfile.TemporaryDirectory() as tmpdir:
            existing_csv = Path(tmpdir) / "rag_dev.csv"
            existing_csv.write_text("konten lama 25 baris", encoding="utf-8")
            with (
                patch("src.experiment_rag_dev._retrieve_dense") as mock_dense,
                patch("src.rag_generate.call_llm") as mock_llm,
            ):
                with self.assertRaises(FileExistsError):
                    run_dev_experiment(limit=1, out_path=existing_csv)
                stderr = io.StringIO()
                with redirect_stderr(stderr):
                    code = experiment_main(["--limit", "1", "--out", str(existing_csv)])
            self.assertEqual(code, 2)
            self.assertIn("--force", stderr.getvalue())
            self.assertEqual(existing_csv.read_text(encoding="utf-8"), "konten lama 25 baris")
            mock_dense.assert_not_called()
            mock_llm.assert_not_called()

            with (
                patch("src.experiment_rag_dev._retrieve_dense", return_value=PASSAGES),
                patch("src.experiment_rag_dev.get_active_model", return_value=("gemini", "gemini-2.5-flash")),
                patch("src.rag_generate.call_llm", return_value=payload),
            ):
                code = experiment_main(["--limit", "1", "--out", str(existing_csv), "--force"])
            self.assertEqual(code, 0)
            self.assertIn("gemini:gemini-2.5-flash", existing_csv.read_text(encoding="utf-8-sig"))


class _DummyResponse:
    def __init__(self, body: str) -> None:
        self._body = body.encode("utf-8")

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> _DummyResponse:
        return self

    def __exit__(self, *_args: object) -> None:
        return None


class HttpRetryTests(unittest.TestCase):
    def test_post_json_mengirim_user_agent_dan_retry_429_berhasil(self):
        seen_headers: list[dict[str, str]] = []
        err_429 = urllib.error.HTTPError(
            "https://api.example.com", 429, "Too Many Requests", {"Retry-After": "1"}, io.BytesIO(b"")
        )
        responses: list[object] = [err_429, _DummyResponse('{"ok": true}')]

        def fake_urlopen(request, timeout=30.0):
            seen_headers.append(dict(request.header_items()))
            item = responses.pop(0)
            if isinstance(item, Exception):
                raise item
            return item

        with (
            patch("urllib.request.urlopen", side_effect=fake_urlopen),
            patch("src.rag_generate.time.sleep") as mock_sleep,
        ):
            parsed = _post_json(
                "https://api.example.com",
                {"a": 1},
                {"Authorization": "Bearer x"},
                10.0,
                max_retries=1,
                retry_delay=5.0,
            )
        self.assertEqual(parsed, {"ok": True})
        self.assertEqual(len(seen_headers), 2)
        self.assertEqual(seen_headers[0].get("User-agent"), "Mozilla/5.0")
        mock_sleep.assert_called_once_with(1.0)

    def test_post_json_gagal_setelah_retry_429_habis(self):
        def always_429(_request, timeout=30.0):
            raise urllib.error.HTTPError(
                "https://api.example.com", 429, "Too Many Requests", None, io.BytesIO(b"")
            )

        with (
            patch("urllib.request.urlopen", side_effect=always_429),
            patch("src.rag_generate.time.sleep") as mock_sleep,
        ):
            with self.assertRaisesRegex(UnavailableError, "429"):
                _post_json("https://api.example.com", {"a": 1}, {}, 10.0, max_retries=2, retry_delay=2.0)
        self.assertEqual(mock_sleep.call_count, 2)
