"""Skrip uji mandiri modul RAG (Orang 5) pada 25 soal DEV.

Menggunakan retrieve_dense milik Orang 4 dan rag_answer milik Orang 5.
Jalankan: python -m src.experiment_rag_dev [--limit 5] [--pause 6] [--out results/coba.csv] [--force]
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from collections import Counter
from pathlib import Path

from .contracts import RetrievedPassage, UnavailableError
from .prepare_data import DATA_DIR
from .question_processing import analyze_question
from .rag_generate import get_active_model, rag_answer

DEFAULT_DEV_PATH = DATA_DIR / "processed" / "qa_dev.csv"
DEFAULT_OUT_PATH = DATA_DIR.parent / "results" / "rag_dev.csv"
OUT_FIELDS = (
    "question_id",
    "question",
    "answer_type",
    "ground_truth",
    "expected_passage_id",
    "retrieved_ids",
    "model",
    "status",
    "rag_answer",
    "rag_passage_id",
    "evidence",
    "note",
)


def _retrieve_dense(question: str, k: int = 3) -> list[RetrievedPassage]:
    from .retrieve_dense import retrieve_dense

    return retrieve_dense(question, k=k)


def _active_model_label() -> str:
    try:
        provider, model = get_active_model()
        return f"{provider}:{model}"
    except UnavailableError:
        return "unavailable"


def run_dev_experiment(
    limit: int | None = None,
    out_path: Path = DEFAULT_OUT_PATH,
    pause: float = 0.0,
    force: bool = False,
) -> list[dict[str, str]]:
    out_path = Path(out_path)
    if out_path.exists() and not force:
        raise FileExistsError(
            f"{out_path} sudah ada dan dilindungi agar tidak tertimpa. "
            "Gunakan --out <path_baru> atau --force untuk menimpa."
        )

    with DEFAULT_DEV_PATH.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if limit is not None:
        rows = rows[:limit]

    model_label = _active_model_label()
    print(f"Model aktif: {model_label}")

    results: list[dict[str, str]] = []
    counts: Counter[str] = Counter()

    for index, row in enumerate(rows):
        if pause > 0 and index > 0:
            time.sleep(pause)
        qid = row["question_id"]
        question = row["question"]
        q_info = analyze_question(question)
        passages = _retrieve_dense(question, k=3)
        retrieved_ids = "|".join(p["passage_id"] for p in passages)

        try:
            ans = rag_answer(question, passages, q_info)
            status = ans["status"]
            rag_ans = ans["answer"] or ""
            rag_pid = ans["passage_id"] or ""
            evidence = ans["evidence"] or ""
            note = ans["note"] or ""
        except UnavailableError as error:
            status = "error"
            rag_ans = ""
            rag_pid = ""
            evidence = ""
            note = str(error)

        counts[status] += 1
        print(f"[{qid}] ({status}) {rag_ans or '-'} | pid={rag_pid or '-'}")
        results.append({
            "question_id": qid,
            "question": question,
            "answer_type": row["answer_type"],
            "ground_truth": row["ground_truth"],
            "expected_passage_id": row["evidence_passage_id"],
            "retrieved_ids": retrieved_ids,
            "model": model_label,
            "status": status,
            "rag_answer": rag_ans,
            "rag_passage_id": rag_pid,
            "evidence": evidence,
            "note": note,
        })

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUT_FIELDS)
        writer.writeheader()
        writer.writerows(results)

    print(f"\nRingkasan ({len(results)} soal, model={model_label}): {dict(counts)}")
    print(f"Hasil disimpan ke {out_path}")
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Uji rag_answer pada soal DEV menggunakan retrieve_dense.")
    parser.add_argument("--limit", type=int, default=None, help="Batasi jumlah soal DEV yang diuji.")
    parser.add_argument(
        "--pause",
        "--jeda",
        type=float,
        default=0.0,
        dest="pause",
        help="Jeda (detik) antarsoal untuk menghindari HTTP 429 pada layanan LLM.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_PATH,
        help=f"Lokasi CSV keluaran (default: {DEFAULT_OUT_PATH}).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Izinkan menimpa berkas --out jika sudah ada.",
    )
    args = parser.parse_args(argv)
    try:
        run_dev_experiment(limit=args.limit, out_path=args.out, pause=args.pause, force=args.force)
    except FileExistsError as error:
        print(error, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
