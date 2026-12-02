"""Skrip uji mandiri modul RAG (Orang 5) pada 25 soal DEV.

Secara default (--retriever auto), memakai retrieve_dense milik Orang 4
dan otomatis fallback ke retrieve_tfidf jika modul/dependensi dense belum tersedia.
Jalankan: python -m src.experiment_rag_dev [--retriever auto|dense|tfidf] [--limit 5]
"""

from __future__ import annotations

import argparse
import csv
import time
from collections import Counter
from pathlib import Path

from .contracts import RetrievedPassage, UnavailableError
from .prepare_data import DATA_DIR
from .question_processing import analyze_question
from .rag_generate import rag_answer

DEFAULT_DEV_PATH = DATA_DIR / "processed" / "qa_dev.csv"
DEFAULT_OUT_PATH = DATA_DIR.parent / "results" / "rag_dev.csv"
OUT_FIELDS = (
    "question_id",
    "question",
    "answer_type",
    "ground_truth",
    "expected_passage_id",
    "retriever",
    "retrieved_ids",
    "status",
    "rag_answer",
    "rag_passage_id",
    "evidence",
    "note",
)


def _call_dense(question: str, k: int = 3) -> list[RetrievedPassage]:
    from .retrieve_dense import retrieve_dense

    return retrieve_dense(question, k=k)


def _call_tfidf(question: str, k: int = 3) -> list[RetrievedPassage]:
    from .retrieve_tfidf import retrieve_tfidf

    return retrieve_tfidf(question, k=k)


def _retrieve_passages(question: str, retriever_mode: str, k: int = 3) -> tuple[str, list[RetrievedPassage]]:
    """Ambil top-k passage sesuai mode retriever (auto mencoba dense lalu fallback ke tfidf)."""
    if retriever_mode == "tfidf":
        return "tfidf", _call_tfidf(question, k=k)
    if retriever_mode == "dense":
        return "dense", _call_dense(question, k=k)
    if retriever_mode != "auto":
        raise ValueError(f"Mode retriever '{retriever_mode}' tidak dikenal.")
    try:
        return "dense", _call_dense(question, k=k)
    except (UnavailableError, ImportError, OSError):
        return "tfidf", _call_tfidf(question, k=k)


def run_dev_experiment(
    limit: int | None = None,
    out_path: Path = DEFAULT_OUT_PATH,
    retriever: str = "auto",
    pause: float = 0.0,
) -> list[dict[str, str]]:
    with DEFAULT_DEV_PATH.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if limit is not None:
        rows = rows[:limit]

    results: list[dict[str, str]] = []
    counts: Counter[str] = Counter()
    fallback_warned = False

    for index, row in enumerate(rows):
        if pause > 0 and index > 0:
            time.sleep(pause)
        qid = row["question_id"]
        question = row["question"]
        q_info = analyze_question(question)
        active_retriever, passages = _retrieve_passages(question, retriever, k=3)
        if retriever == "auto" and active_retriever == "tfidf" and not fallback_warned:
            print("[Info] retrieve_dense belum tersedia/terpasang, memakai retrieve_tfidf sebagai fallback.")
            fallback_warned = True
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
        print(f"[{qid}] ({active_retriever} -> {status}) {rag_ans or '-'} | pid={rag_pid or '-'}")
        results.append({
            "question_id": qid,
            "question": question,
            "answer_type": row["answer_type"],
            "ground_truth": row["ground_truth"],
            "expected_passage_id": row["evidence_passage_id"],
            "retriever": active_retriever,
            "retrieved_ids": retrieved_ids,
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

    print(f"\nRingkasan ({len(results)} soal): {dict(counts)}")
    print(f"Hasil disimpan ke {out_path}")
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Uji rag_answer pada soal DEV (dense otomatis, fallback TF-IDF).")
    parser.add_argument(
        "--retriever",
        choices=("auto", "dense", "tfidf"),
        default="auto",
        help="Pilih retriever: auto (default: dense lalu fallback tfidf), dense, atau tfidf.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Batasi jumlah soal DEV yang diuji.")
    parser.add_argument(
        "--pause",
        "--jeda",
        type=float,
        default=0.0,
        dest="pause",
        help="Jeda (detik) antarsoal untuk menghindari HTTP 429 pada layanan LLM.",
    )
    args = parser.parse_args(argv)
    run_dev_experiment(limit=args.limit, retriever=args.retriever, pause=args.pause)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
