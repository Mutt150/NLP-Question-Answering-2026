"""Evaluasi dua sistem pada pertanyaan buatan kelompok (milik Orang 4).

Alur: baca qa_test.csv -> kirim HANYA kolom question ke run_classic/run_rag -> simpan prediksi ->
isi usulan benar/salah otomatis -> tim memeriksa dan memperbaiki kolom *_correct secara manual ->
hitung akurasi dari berkas yang sudah diperiksa.

Pemakaian:
    python -m src.evaluate --test data/qa_test.csv --out results/evaluation_results.csv
    python -m src.evaluate --dev                       # uji coba pada soal DEV
    python -m src.evaluate --dev --jeda 10 --ulang 3   # bila LLM membalas HTTP 429 (batas pemakaian)
    python -m src.evaluate --summarize results/evaluation_results.csv
    python -m src.evaluate --retrieval data/qa_dev.csv data/qa_dev_tambahan.csv --retriever both
"""

import argparse
import csv
import re
import sys
import textwrap
import time
import unicodedata
from pathlib import Path

from .contracts import EvaluationRow, UnavailableError
from .prepare_data import DATA_DIR, DEV_FIELDS, make_passage_id, read_rows

ROOT = DATA_DIR.parent
TEST_FIELDS = (
    "question_id", "author", "question", "answer_type", "ground_truth",
    "evidence_doc_id", "evidence_paragraph", "evidence_text",
)
# qa_test.csv boleh memuat kolom tambahan evidence_passage_id (misalnya DOC001_P04) di ujung.
TEST_FIELDS_WITH_ID = (*TEST_FIELDS, "evidence_passage_id")
RESULT_FIELDS = (
    "question_id", "question", "ground_truth", "classic_answer", "classic_passage_id", "classic_correct",
    "rag_answer", "rag_passage_id", "rag_correct", "error_reason",
)
NOT_FOUND_TRUTH = "tidak ditemukan"



# Angka dalam kata (dan bentuk "ke-" seperti kedelapan) disamakan dengan angkanya: "tiga" = "3".
# Bilangan majemuk dibaca utuh: "dua puluh tiga" = "23", bukan "2" dan "3" terpisah.
_NUMBER_WORDS = {"nol": 0, "satu": 1, "dua": 2, "tiga": 3, "empat": 4, "lima": 5, "enam": 6, "tujuh": 7,
                 "delapan": 8, "sembilan": 9, "sepuluh": 10, "sebelas": 11}
_UNITS = {word: value for word, value in _NUMBER_WORDS.items() if value <= 9}
_COMPOUND_WORDS = {"belas", "puluh", "ratus", "ribu", "seratus", "seribu"}


def _spoken_number(words: list[str]) -> int | None:
    """Ubah rangkaian kata bilangan (mis. dua puluh tiga, seratus lima belas, dua ribu) jadi satu bilangan.
    Kembalikan None bila urutannya bukan bilangan yang wajar."""
    total = chunk = 0
    pending = None  # satuan yang menunggu pengali (belas/puluh/ratus/ribu)
    for word in words:
        if word in _UNITS:
            if pending is not None:
                return None
            pending = _UNITS[word]
        elif word in ("sepuluh", "sebelas", "seratus"):
            if pending is not None:
                return None
            chunk += {"sepuluh": 10, "sebelas": 11, "seratus": 100}[word]
        elif word == "seribu":
            if pending is not None:
                return None
            total += 1000
        elif word in ("belas", "puluh", "ratus"):
            if pending is None:
                return None
            chunk += 10 + pending if word == "belas" else pending * (10 if word == "puluh" else 100)
            pending = None
        elif word == "ribu":
            value = chunk + (pending or 0)
            if value == 0:
                return None
            total += value * 1000
            chunk, pending = 0, None
        else:
            return None
    return total + chunk + (pending or 0)


def _is_number_word(token: str) -> bool:
    return token in _NUMBER_WORDS or token in _COMPOUND_WORDS


def _tokenize_numbers(tokens: list[str]) -> list[str]:
    """Samakan kata bilangan dengan angka. Rangkaian kata bilangan yang berurutan dibaca sebagai satu bilangan."""
    result: list[str] = []
    index = 0
    while index < len(tokens):
        token = tokens[index]
        word = token[2:] if token.startswith("ke") and token[2:] in _NUMBER_WORDS else token
        if not _is_number_word(word):
            result.append(token)
            index += 1
            continue
        run = [word]
        end = index + 1
        while end < len(tokens) and _is_number_word(tokens[end]):
            run.append(tokens[end])
            end += 1
        value = _spoken_number(run)
        if value is not None:
            result.append(str(value))
        else:  # rangkaian tidak wajar: ubah kata satu per satu seperti biasa
            result.extend(str(_NUMBER_WORDS[w]) if w in _NUMBER_WORDS else w for w in run)
        index = end
    return result


def normalize_text(text: str, numerals: bool = True) -> str:
    """Huruf kecil, tanda baca dibuang, spasi dirapikan; bila `numerals`, kata bilangan diubah jadi angka.

    Angka dibaca utuh: pemisah ribuan dibuang ("1.923" = "1923"), sedangkan desimal atau rentang ("2,3",
    "2-3", "2.3") tetap satu token ("2_3") sehingga tidak pernah sama dengan "3" atau "23".
    """
    text = unicodedata.normalize("NFKC", text).casefold()
    text = re.sub(r"(?<![\d.,])\d{1,3}(?:\.\d{3})+(?!\d)", lambda m: m.group().replace(".", ""), text)
    text = re.sub(r"(?<=\d)[.,\-\u2013](?=\d)", "_", text)
    tokens = re.sub(r"[^\w\s]", " ", text).split()
    if numerals:
        tokens = _tokenize_numbers(tokens)
    return " ".join(tokens)


def _normalize(text: str) -> str:
    return normalize_text(text)


def auto_grade(ground_truth: str, answer: str | None) -> bool:
    """SEMENTARA (usulan otomatis, diganti penilaian manual tim). Usulan penilaian: jawaban benar jika seluruh jawaban acuan termuat utuh dalam jawaban sistem.

    Ini hanya titik awal. Jawaban parsial ("1922" untuk "3 Juli 1922") dinilai salah, sedangkan jawaban
    yang memuat acuan di tengah kalimat panjang dinilai benar. Angka dalam kata disamakan dengan angkanya
    ("tiga orang" = "3 orang"). Jawaban setara yang kata penyertanya beda (misalnya "kedelapan anaknya" untuk
    "8 orang") tetap harus dinilai manual. Tim wajib memeriksa maknanya satu per satu.
    """
    truth = _normalize(ground_truth)
    if truth.startswith(NOT_FOUND_TRUTH):
        return answer is None
    if answer is None:
        return False
    return f" {truth} " in f" {_normalize(answer)} "


def _run_system(run, question: str, retries: int = 0, retry_wait: float = 30.0,
                ) -> tuple[str | None, str | None, bool | None, str | None]:
    """Jalankan satu sistem. Kembalikan (jawaban, id passage, usulan benar/salah, catatan).
    Galat batas pemakaian layanan (HTTP 429) diulang sampai `retries` kali dengan jeda `retry_wait` detik."""
    attempt = 0
    while True:
        try:
            result = run(question)
            break
        except Exception as error:  # Satu soal yang gagal (apa pun penyebabnya) tidak boleh menghentikan soal lain.
            if "429" in str(error) and attempt < retries:
                attempt += 1
                time.sleep(retry_wait)
                continue
            return None, None, None, f"{type(error).__name__}: {error}"
    status = result["status"]
    note = None if status == "answered" else status
    return result["answer"], result["passage_id"], None, note


def _detect_fields(path: Path, base: tuple[str, ...]) -> tuple[str, ...]:
    """Kolom `base`, atau `base` + evidence_passage_id bila itu yang ada di header (hasil merge_questions,
    data/processed/qa_dev.csv). Header lain dikembalikan sebagai `base` agar read_rows memberi pesan galat."""
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        header = tuple(next(csv.reader(handle), ()))
    with_id = base if base[-1:] == ("evidence_passage_id",) else (*base, "evidence_passage_id")
    return with_id if header == with_id else base


def _detect_test_fields(path: Path) -> tuple[str, ...]:
    return _detect_fields(path, TEST_FIELDS)


def evaluate_all(qa_test: Path, fields: tuple[str, ...] | None = None, pause: float = 0.0,
                 retries: int = 0, retry_wait: float = 30.0, progress=None) -> list[EvaluationRow]:
    """Baca CSV uji. Kirim hanya question ke run_classic/run_rag sebelum penilaian.
    `pause` = jeda (detik) antarsoal agar tidak melewati batas pemakaian layanan LLM;
    `retries` = jumlah percobaan ulang saat layanan membalas HTTP 429."""
    # BERGANTUNG (belum teruji dengan modul asli): run_classic memakai Orang 2 (analyze_question,
    # retrieve_tfidf) dan Orang 3 (extract_answer); run_rag memakai Orang 2 (analyze_question) dan
    # Orang 5 (rag_answer). Kode di sini tidak perlu diganti saat modul mereka masuk.
    from .main import run_classic, run_rag

    questions = read_rows(Path(qa_test), _detect_fields(qa_test, fields or TEST_FIELDS))
    if len({q["question_id"] for q in questions}) != len(questions):
        raise ValueError("question_id berulang di berkas uji.")

    rows: list[EvaluationRow] = []
    for index, item in enumerate(questions, start=1):
        if progress:
            progress(index, len(questions), item["question_id"])
        if pause and index > 1:
            time.sleep(pause)
        notes = []
        outputs = {}
        for name, run in (("classic", run_classic), ("rag", run_rag)):
            answer, passage_id, _, note = _run_system(run, item["question"], retries, retry_wait)
            failed = note is not None and note not in ("needs_review", "not_found")
            # Jawaban acuan baru dipakai di sini, sesudah prediksi selesai.
            correct = None if failed else auto_grade(item["ground_truth"], answer)
            outputs[name] = (answer, passage_id, correct)
            if note:
                notes.append(f"{name}: {note}")
        rows.append(EvaluationRow(
            question_id=item["question_id"], question=item["question"], ground_truth=item["ground_truth"],
            classic_answer=outputs["classic"][0], classic_passage_id=outputs["classic"][1],
            classic_correct=outputs["classic"][2],
            rag_answer=outputs["rag"][0], rag_passage_id=outputs["rag"][1], rag_correct=outputs["rag"][2],
            error_reason="; ".join(notes) or None,
        ))
    return rows


def write_results(rows: list[EvaluationRow], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:  # BOM agar terbaca benar di Excel.
        writer = csv.DictWriter(handle, fieldnames=RESULT_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: "" if row[key] is None else row[key] for key in RESULT_FIELDS})


def _parse_flag(value: str, where: str) -> bool | None:
    value = value.strip().casefold()
    if value == "":
        return None
    if value in ("true", "benar", "1"):
        return True
    if value in ("false", "salah", "0"):
        return False
    raise ValueError(f"{where}: nilai benar/salah tidak dikenal: {value!r}. Isi TRUE, FALSE, atau kosongkan.")


def read_results(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, strict=True)
        if tuple(reader.fieldnames or ()) != RESULT_FIELDS:
            raise ValueError(f"Kolom {Path(path).name} harus {', '.join(RESULT_FIELDS)}.")
        rows = []
        for row in reader:
            if None in row:
                raise ValueError(f"Baris {reader.line_num}: kolom berlebih.")
            for key in ("classic_correct", "rag_correct"):
                row[key] = _parse_flag(row[key], f"Baris {reader.line_num} kolom {key}")
            rows.append(row)
    return rows


def summarize(rows: list[dict]) -> dict:
    """Akurasi = jawaban benar / jumlah soal x 100, dihitung hanya bila SEMUA soal sudah dinilai.
    Selama masih ada yang belum dinilai (misalnya layanan LLM kena batas pemakaian), akurasi diisi None
    dan `complete` bernilai False, supaya soal yang belum dinilai tidak terbaca sebagai jawaban salah."""
    total = len(rows)
    if total == 0:
        raise ValueError("Tidak ada baris untuk dirangkum.")
    summary = {"total": total}
    for name in ("classic", "rag"):
        flags = [row[f"{name}_correct"] for row in rows]
        correct = sum(flag is True for flag in flags)
        ungraded = sum(flag is None for flag in flags)
        summary[name] = {
            "correct": correct, "wrong": sum(flag is False for flag in flags), "ungraded": ungraded,
            "accuracy": None if ungraded else round(correct / total * 100, 2),
        }
    summary["complete"] = all(summary[name]["ungraded"] == 0 for name in ("classic", "rag"))
    return summary


def evaluate_retrieval(path: Path, retriever, k: int = 3) -> list[dict]:
    """Hit@k: apakah passage bukti ada di top-k. Dipakai pada qa_dev.csv untuk menyetel, atau pada
    qa_test.csv untuk menganalisis kegagalan SESUDAH evaluasi (jangan menyetel metode dari soal final)."""
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        items = list(csv.DictReader(handle))
    needed = {"question_id", "question"}
    has_id = bool(items) and "evidence_passage_id" in items[0]
    has_pair = bool(items) and {"evidence_doc_id", "evidence_paragraph"} <= set(items[0])
    if not items or not needed <= set(items[0]) or not (has_id or has_pair):
        raise ValueError("Berkas harus memuat kolom question_id, question, dan evidence_passage_id "
                         "(atau evidence_doc_id dan evidence_paragraph), serta minimal satu baris.")
    results = []
    for item in items:
        target = (item.get("evidence_passage_id") or "").strip() or make_passage_id(
            item["evidence_doc_id"], int(item["evidence_paragraph"]))
        hits = list(retriever(item["question"], k=k))
        ids = [hit["passage_id"] for hit in hits]
        rank = ids.index(target) + 1 if target in ids else None
        results.append({"question_id": item["question_id"], "question": item["question"],
                        "ground_truth": item.get("ground_truth", ""), "evidence_text": item.get("evidence_text", ""),
                        "evidence_passage_id": target, "rank": rank, "hit": rank is not None,
                        "retrieved": ids, "hits": hits})
    return results


def _load_retriever(name: str):
    if name == "dense":
        from .retrieve_dense import retrieve_dense
        return retrieve_dense
    # BERGANTUNG: retrieve_tfidf milik Orang 2, belum teruji dengan modul asli.
    from .retrieve_tfidf import retrieve_tfidf
    return retrieve_tfidf


def _sentence_viewer(name: str):
    """Pemilih kalimat untuk tampilan rinci (hanya dense yang punya)."""
    if name == "dense":
        from .retrieve_dense import best_sentence
        return best_sentence
    return None


def _wrap(text: str, indent: int) -> str:
    return textwrap.fill(text, width=100, initial_indent=" " * indent, subsequent_indent=" " * indent)


def _print_retrieval_detail(name: str, results: list[dict], sentence_of=None, only_misses: bool = False) -> None:
    """Per soal: pertanyaan, passage bukti yang seharusnya, lalu tiga hasil retrieval dengan tanda BENAR/-."""
    print(f"\n===== {name} =====")
    shown = 0
    for r in results:
        if only_misses and r["hit"]:
            continue
        shown += 1
        status = f"ditemukan di peringkat {r['rank']}" if r["hit"] else "TIDAK masuk top-3"
        print(f"\n{r['question_id']}  {r['question']}")
        if r["ground_truth"]:
            print(f"  jawaban acuan : {r['ground_truth']}")
        print(f"  passage bukti : {r['evidence_passage_id']}  ({status})")
        if r["evidence_text"]:
            print(_wrap("kutipan bukti : " + r["evidence_text"], 2))
        for position, hit in enumerate(r["hits"], start=1):
            mark = "BENAR" if hit["passage_id"] == r["evidence_passage_id"] else "-"
            print(f"  {position}. {hit['passage_id']}  skor={hit['score']:.4f}  {mark}")
            if sentence_of is not None:
                print(_wrap(sentence_of(r["question"], hit["text"]), 7))
    if shown == 0:
        print("(tidak ada soal yang gagal)")


def _print_retrieval(results_by_name: dict[str, list[dict]]) -> None:
    """Tampilkan peringkat bukti per soal dan metrik Hit@1, Hit@3, serta MRR@3."""
    names = list(results_by_name)
    ids = [r["question_id"] for r in results_by_name[names[0]]]
    print("soal      " + "  ".join(f"{name:>6}" for name in names) + "   passage bukti")
    for index, question_id in enumerate(ids):
        ranks = [results_by_name[name][index]["rank"] for name in names]
        evidence = results_by_name[names[0]][index]["evidence_passage_id"]
        print(f"{question_id:<9} " + "  ".join(f"{(r if r else '-'):>6}" for r in ranks) + f"   {evidence}")

    for name in names:
        results = results_by_name[name]
        total = len(results)
        if total == 0:
            print(f"{name}: tidak ada soal untuk dievaluasi.")
            continue

        ranks = [r["rank"] for r in results]
        hit1 = sum(rank == 1 for rank in ranks)
        hit3 = sum(rank is not None and rank <= 3 for rank in ranks)
        reciprocal_rank_sum = sum(
            1 / rank for rank in ranks
            if rank is not None and rank <= 3
        )
        mrr_at_3 = reciprocal_rank_sum / total

        print(f"Hit@1 {name}: {hit1}/{total} = {hit1 / total * 100:.1f}%")
        print(f"Hit@3 {name}: {hit3}/{total} = {hit3 / total * 100:.1f}%")
        print(f"MRR@3  {name}: {mrr_at_3:.4f}")


def _print_summary(summary: dict) -> None:
    labels = {"classic": "QA tanpa LLM (TF-IDF + ekstraksi)", "rag": "RAG (embedding + LLM)"}
    for name in ("classic", "rag"):
        s = summary[name]
        line = f"{labels[name]}: benar {s['correct']}, salah {s['wrong']}, belum dinilai {s['ungraded']} dari {summary['total']} soal"
        if s["ungraded"]:
            print(f"{line} -> evaluasi belum lengkap (akurasi belum dapat dihitung)")
        else:
            print(f"{line} -> akurasi {s['accuracy']}%")
    if not summary["complete"]:
        print("Catatan: soal yang belum dinilai bukan jawaban salah. Biasanya penyebabnya galat (misalnya layanan LLM "
              "kena batas pemakaian, HTTP 429). Lihat kolom error_reason, lalu jalankan ulang (--jeda dan --ulang) "
              "atau nilai manual sebelum akurasi dilaporkan.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluasi QA klasik dan RAG pada soal uji kelompok.")
    parser.add_argument("--test", type=Path, help="Default data/qa_test.csv.")
    parser.add_argument("--out", type=Path, help="Default results/evaluation_results.csv (atau evaluation_dev.csv jika --dev).")
    parser.add_argument("--dev", action="store_true",
                        help="Uji coba pada data/qa_dev.csv, bukan soal final. Hasil ke results/evaluation_dev.csv.")
    parser.add_argument("--force", action="store_true", help="Timpa berkas hasil yang sudah ada.")
    parser.add_argument("--jeda", type=float, default=0.0,
                        help="Jeda (detik) antarsoal supaya tidak melewati batas pemakaian LLM, misalnya 10.")
    parser.add_argument("--ulang", type=int, default=0,
                        help="Berapa kali mengulang bila layanan LLM membalas HTTP 429 (menunggu 30 detik tiap ulangan).")
    parser.add_argument("--summarize", type=Path, help="Hitung akurasi dari CSV hasil yang sudah diperiksa.")
    parser.add_argument("--retrieval", type=Path, nargs="+",
                        help="Hitung Hit@1, Hit@3, dan MRR@3 dari satu atau beberapa CSV soal.")
    parser.add_argument("--retriever", choices=("dense", "tfidf", "both"), default="dense")
    parser.add_argument("--detail", action="store_true", help="Dengan --retrieval: tampilkan hasil per soal beserta penanda BENAR.")
    parser.add_argument("--hanya-gagal", action="store_true", help="Dengan --retrieval: tampilkan rinci hanya soal yang buktinya tidak masuk top-3.")
    args = parser.parse_args(argv)
    try:
        if args.summarize:
            _print_summary(summarize(read_results(args.summarize)))
        elif args.retrieval:
            names = ("dense", "tfidf") if args.retriever == "both" else (args.retriever,)
            results_by_name = {}
            for name in names:
                try:
                    retriever = _load_retriever(name)
                    results_by_name[name] = [r for path in args.retrieval for r in evaluate_retrieval(path, retriever)]
                except (UnavailableError, ImportError, OSError) as error:
                    if len(names) == 1:
                        raise
                    print(f"[{name}] dilewati: {error}", file=sys.stderr)
            if not results_by_name:
                raise UnavailableError("Tidak ada retriever yang dapat dijalankan.")
            if args.detail or args.hanya_gagal:
                for name, results in results_by_name.items():
                    _print_retrieval_detail(name, results, _sentence_viewer(name), only_misses=args.hanya_gagal)
                print()
            _print_retrieval(results_by_name)
        else:
            test = args.test or DATA_DIR / ("qa_dev.csv" if args.dev else "qa_test.csv")
            out = args.out or ROOT / "results" / ("evaluation_dev.csv" if args.dev else "evaluation_results.csv")
            if out.exists() and not args.force:
                print(f"{out} sudah ada dan mungkin berisi penilaian manual. Pakai --force untuk menimpa.",
                      file=sys.stderr)
                return 2
            rows = evaluate_all(
                test, DEV_FIELDS if args.dev else TEST_FIELDS, pause=args.jeda, retries=args.ulang,
                progress=lambda i, n, qid: print(f"[{i}/{n}] {qid}", file=sys.stderr, flush=True))
            write_results(rows, out)
            print(f"{len(rows)} soal dievaluasi. Hasil: {out}")
            print("Kolom *_correct baru usulan otomatis. Periksa maknanya, perbaiki di CSV, lalu jalankan --summarize.")
            if args.dev:
                print("Catatan: ini uji coba pada soal DEV (dipakai untuk pengembangan), bukan evaluasi akhir.")
    except (UnavailableError, ImportError, OSError) as error:
        print(f"Tidak dapat dijalankan. {error}", file=sys.stderr)
        return 3
    except (ValueError, KeyError) as error:
        print(f"Periksa input atau kontrak data. {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
