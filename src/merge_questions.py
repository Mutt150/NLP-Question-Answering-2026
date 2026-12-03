"""Gabungkan dan periksa soal uji final (milik Orang 4).

Dua cara pakai:
  python -m src.merge_questions            gabungkan data/qa_test_parts/*.csv menjadi data/qa_test.csv
  python -m src.merge_questions --cek data/qa_test.csv    hanya periksa berkas soal yang sudah ada

Kolom berkas anggota (urutan persis): author,question,answer_type,ground_truth,evidence_doc_id,evidence_paragraph,evidence_text
Hasil gabungan memuat kolom tambahan evidence_passage_id (misalnya DOC001_P04) yang dapat dibaca evaluator.
Pemeriksaan: jumlah soal, soal ganda (tanda baca, huruf besar/kecil, dan angka-kata diabaikan), kesamaan dengan soal DEV
(pertanyaan yang sama, atau bukti dan jawaban yang sama), tipe jawaban, kutipan bukti, dan kecocokan jawaban dengan kutipan.
"""

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path
from typing import get_args

from .contracts import AnswerType, CorpusPassage
from .evaluate import TEST_FIELDS, TEST_FIELDS_WITH_ID, normalize_text
from .prepare_data import DATA_DIR, load_corpus, make_passage_id, read_rows

PART_FIELDS = TEST_FIELDS[1:]  # sama dengan soal final, tanpa question_id (ID diberikan saat digabung)
PARTS_DIR = DATA_DIR / "qa_test_parts"


def _key(text: str) -> str:
    return normalize_text(text)


def _numbers(text: str) -> set[str]:
    return {token for token in normalize_text(text).split() if token.isdigit()}


def validate_rows(rows: list[dict[str, str]], passages: list[CorpusPassage], dev_questions=(), dev_rows=(),
                  per_author: int | None = None, total: int | None = None) -> tuple[list[str], list[str]]:
    """Periksa soal. Kembalikan (masalah, peringatan). Masalah harus diperbaiki, peringatan cukup dicocokkan manual."""
    texts = {p["passage_id"]: p["text"] for p in passages}
    dev_by_question = {_key(q): "DEV" for q in dev_questions}
    dev_by_pair: dict[tuple[str, str], str] = {}
    for dev in dev_rows:
        qid = dev.get("question_id") or "DEV"
        dev_by_question.setdefault(_key(dev["question"]), qid)
        try:
            dev_pid = make_passage_id(dev["evidence_doc_id"], int(dev["evidence_paragraph"]))
        except (KeyError, ValueError):
            continue
        dev_by_pair.setdefault((dev_pid, _key(dev["ground_truth"])), qid)

    problems: list[str] = []
    warnings: list[str] = []
    seen_question: dict[str, str] = {}
    seen_pair: dict[tuple[str, str], str] = {}
    for row in rows:
        who = f"{row.get('question_id') or row['author']}: {row['question'][:40]}"
        owner = row["author"]
        if row["answer_type"] not in get_args(AnswerType):
            problems.append(f"{who} -> answer_type {row['answer_type']!r} tidak dikenal.")
        question_key = _key(row["question"])
        if question_key in seen_question:
            problems.append(f"{who} -> pertanyaan sama dengan milik {seen_question[question_key]}.")
        seen_question.setdefault(question_key, owner)
        if question_key in dev_by_question:
            problems.append(f"{who} -> sama dengan soal DEV ({dev_by_question[question_key]}); buat soal baru.")
        try:
            passage_id = make_passage_id(row["evidence_doc_id"], int(row["evidence_paragraph"]))
        except ValueError:
            problems.append(f"{who} -> evidence_paragraph harus bilangan bulat.")
            continue
        given_id = (row.get("evidence_passage_id") or "").strip()
        if given_id and given_id != passage_id:
            problems.append(f"{who} -> evidence_passage_id {given_id} tidak cocok dengan {passage_id}.")
        pair = (passage_id, _key(row["ground_truth"]))
        if pair in seen_pair:
            problems.append(f"{who} -> bukti dan jawabannya sama dengan soal milik {seen_pair[pair]}.")
        seen_pair.setdefault(pair, owner)
        if pair in dev_by_pair:
            problems.append(f"{who} -> bukti dan jawabannya sama dengan soal DEV ({dev_by_pair[pair]}); buat soal baru.")
        if passage_id not in texts:
            problems.append(f"{who} -> passage bukti {passage_id} tidak ada.")
        elif row["evidence_text"] not in texts[passage_id]:
            problems.append(f"{who} -> evidence_text tidak ditemukan persis di {passage_id}.")
        elif row["ground_truth"] in row["evidence_text"]:
            pass  # cocok persis
        elif _key(row["ground_truth"]) in _key(row["evidence_text"]):
            warnings.append(f"{who} -> jawaban acuan setara dengan teks bukti (angka dalam kata); "
                            "cocokkan maknanya saat memeriksa hasil.")
        elif row["answer_type"] == "NUMBER" and _numbers(row["ground_truth"]) and \
                _numbers(row["ground_truth"]) <= _numbers(row["evidence_text"]):
            warnings.append(f"{who} -> angka pada jawaban acuan ada di bukti, tetapi kata penyertanya berbeda "
                            "(misalnya \"8 orang\" untuk \"kedelapan anaknya\"); cocokkan maknanya saat memeriksa hasil.")
        else:
            problems.append(f"{who} -> ground_truth tidak termuat di evidence_text.")
    if per_author is not None:
        for author, count in Counter(row["author"] for row in rows).items():
            if count != per_author:
                problems.append(f"{author} punya {count} soal, seharusnya {per_author}.")
    if total is not None and len(rows) != total:
        problems.append(f"Jumlah soal {len(rows)}, seharusnya {total}.")
    return problems, warnings


def merge_questions_with_warnings(parts_dir: Path, passages: list[CorpusPassage], dev_questions=None, dev_rows=(),
                                  per_author: int = 4, total: int = 20) -> tuple[list[dict[str, str]], list[str]]:
    """Validasi semua berkas anggota, kumpulkan SEMUA masalah sekaligus, lalu beri ID TEST001 dst."""
    files = sorted(Path(parts_dir).glob("*.csv"))
    if not files:
        raise ValueError(f"Tidak ada berkas .csv di {parts_dir}.")
    problems: list[str] = []
    rows: list[dict[str, str]] = []
    for path in files:
        try:
            rows.extend(read_rows(path, PART_FIELDS))
        except ValueError as error:
            problems.append(str(error))
    more, warnings = validate_rows(rows, passages, dev_questions or (), dev_rows, per_author, total)
    problems += more
    if problems:
        raise ValueError("Soal belum lolos pemeriksaan:\n- " + "\n- ".join(problems))
    merged = []
    for i, row in enumerate(rows, start=1):
        merged.append({"question_id": f"TEST{i:03d}", **row,
                       "evidence_passage_id": make_passage_id(row["evidence_doc_id"], int(row["evidence_paragraph"]))})
    return merged, warnings


def merge_questions(parts_dir: Path, passages: list[CorpusPassage], dev_questions=None, dev_rows=(),
                    per_author: int = 4, total: int = 20) -> list[dict[str, str]]:
    return merge_questions_with_warnings(parts_dir, passages, dev_questions, dev_rows, per_author, total)[0]


def check_file(path: Path, passages: list[CorpusPassage], dev_rows=(), per_author: int | None = 4,
               total: int | None = 20) -> tuple[list[str], list[str]]:
    """Periksa berkas soal uji yang sudah jadi (8 kolom, atau 9 kolom dengan evidence_passage_id)."""
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = tuple(reader.fieldnames or ())
        rows = list(reader)
    if columns not in (TEST_FIELDS, TEST_FIELDS_WITH_ID):
        return [f"Kolom {Path(path).name} harus {', '.join(TEST_FIELDS)} (boleh ditambah evidence_passage_id)."], []
    empty = [f"{r['question_id']}: kolom {k} kosong" for r in rows for k in TEST_FIELDS if not (r[k] or "").strip()]
    problems, warnings = validate_rows(rows, passages, (), dev_rows, per_author, total)
    ids = Counter(r["question_id"] for r in rows)
    problems += [f"question_id {i} berulang." for i, n in ids.items() if n > 1]
    return empty + problems, warnings


def _read_dev_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Gabungkan atau periksa soal uji final.")
    parser.add_argument("--parts", type=Path, default=PARTS_DIR)
    parser.add_argument("--out", type=Path, default=DATA_DIR / "qa_test.csv")
    parser.add_argument("--per-author", type=int, default=4)
    parser.add_argument("--total", type=int, default=20)
    parser.add_argument("--force", action="store_true", help="Timpa qa_test.csv yang sudah ada.")
    parser.add_argument("--cek", type=Path, help="Hanya periksa berkas soal yang sudah ada, tanpa menulis apa pun.")
    parser.add_argument("--dev", type=Path, default=DATA_DIR / "qa_dev.csv", help="Berkas soal DEV untuk cek duplikat.")
    args = parser.parse_args(argv)
    try:
        dev_rows = _read_dev_rows(args.dev)
        if args.cek:
            problems, warnings = check_file(args.cek, load_corpus(), dev_rows, args.per_author, args.total)
            for text in warnings:
                print("Peringatan:", text)
            if problems:
                print("Soal belum lolos pemeriksaan:\n- " + "\n- ".join(problems), file=sys.stderr)
                return 2
            print(f"{args.cek} lolos pemeriksaan ({len(warnings)} peringatan untuk dicocokkan manual).")
            return 0
        if args.out.exists() and not args.force:
            print(f"{args.out} sudah ada. Pakai --force untuk menimpa, atau --cek untuk memeriksanya saja.", file=sys.stderr)
            return 2
        rows, warnings = merge_questions_with_warnings(args.parts, load_corpus(), None, dev_rows, args.per_author, args.total)
    except (ValueError, OSError) as error:
        print(error, file=sys.stderr)
        return 2
    with args.out.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=TEST_FIELDS_WITH_ID)
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} soal digabung ke {args.out}")
    for author, count in Counter(r["author"] for r in rows).items():
        print(f"  {author}: {count} soal")
    print("  Tipe jawaban:", dict(Counter(r["answer_type"] for r in rows)))
    for text in warnings:
        print("Peringatan:", text)
    print("Catatan: pemeriksaan silang oleh teman tetap harus dilakukan manual.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
