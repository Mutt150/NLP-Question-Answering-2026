"""Generator RAG berbasis LLM milik Orang 5 (Ammar)."""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable

from .contracts import Answer, AnswerType, QuestionInfo, RetrievedPassage, UnavailableError

_REPO_ROOT = Path(__file__).resolve().parents[1]
_ENV_PATH = _REPO_ROOT / ".env"

_DEFAULT_MODELS = {
    "gemini": "gemini-2.5-flash",
    "groq": "llama-3.3-70b-versatile",
    "openai": "gpt-4o-mini",
}

_MONTH_NAMES = (
    "januari", "februari", "maret", "april", "mei", "juni",
    "juli", "agustus", "september", "oktober", "november", "desember",
)

_NUMBER_WORDS = {
    "nol", "satu", "dua", "tiga", "empat", "lima", "enam", "tujuh", "delapan",
    "sembilan", "sepuluh", "sebelas", "belas", "puluh", "ratus", "ribu", "juta",
    "miliar", "pertama", "kedua", "ketiga", "keempat", "kelima",
}

_ABBREVIATIONS = {"dr", "drs", "ir", "prof", "h", "hj", "mr", "no", "dll", "dsb", "dst", "st", "kh", "tn", "ny", "nn"}

_REQUIRED_LLM_KEYS = frozenset({"found", "answer", "passage_id", "evidence"})
_MONTH_PATTERN = "|".join(_MONTH_NAMES)
_MONTH_RE = re.compile(rf"\b(?:{_MONTH_PATTERN})\b")
_FULL_DATE_RE = re.compile(rf"\b(\d{{1,2}})\s+({_MONTH_PATTERN})\s+(\d{{3,4}})\b", re.IGNORECASE)
_DAY_MONTH_RE = re.compile(rf"\b(\d{{1,2}})\s+({_MONTH_PATTERN})\b", re.IGNORECASE)
_MONTH_YEAR_RE = re.compile(rf"\b({_MONTH_PATTERN})\s+(\d{{3,4}})\b", re.IGNORECASE)
_NUMERIC_DATE_RE = re.compile(r"\b(\d{1,2})[-/](\d{1,2})[-/](\d{2,4})\b")
_NUMBER_UNIT_RE = re.compile(
    r"\b(\d+(?:[.,]\d+)?)\s+(tahun|bulan|hari|abad|orang|anak|putra|putri|kali|persen|km|meter|m)\b",
    re.IGNORECASE,
)


def _load_dotenv(env_path: Path | None = None) -> dict[str, str]:
    """Baca pasangan KEY=VALUE dari file .env tanpa mengubah os.environ."""
    path = _ENV_PATH if env_path is None else Path(env_path)
    if not path.is_file():
        return {}
    values: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and ((val[0] == val[-1] == '"') or (val[0] == val[-1] == "'")):
            val = val[1:-1]
        if key:
            values[key] = val
    return values


def _get_config(key: str, dotenv: dict[str, str], default: str | None = None) -> str | None:
    """Ambil konfigurasi dari environment variable dengan fallback file .env."""
    value = os.environ.get(key)
    if value is not None and value.strip():
        return value.strip()
    env_val = dotenv.get(key)
    if env_val is not None and env_val.strip():
        return env_val.strip()
    return default


def build_prompt(question: str, passages: list[RetrievedPassage], q_info: QuestionInfo) -> str:
    """Susun prompt terstruktur dari pertanyaan, analisis tipe, dan passage hasil retrieval."""
    answer_type = q_info.get("answer_type", "OTHER")
    cues = q_info.get("relation_cues") or []
    cues_text = ", ".join(cues) if cues else "-"
    passages_block = "\n\n".join(
        f"[{p['passage_id']}] {p['text']}" for p in passages
    )
    return (
        "Anda adalah asisten tanya-jawab faktual Bahasa Indonesia untuk korpus biografi pahlawan nasional.\n"
        "Jawab pertanyaan HANYA berdasarkan passage yang diberikan di bawah ini.\n"
        "Jangan gunakan pengetahuan luar dan jangan mengarang fakta.\n\n"
        "Aturan jawaban:\n"
        f"- Tipe jawaban yang diharapkan: {answer_type}\n"
        f"- Petunjuk relasi pertanyaan: {cues_text}\n"
        "- Berikan jawaban singkat berupa entitas atau frasa inti saja tanpa kalimat pengantar atau preposisi berlebih.\n"
        "- Pertahankan satuan atau keterangan ukuran bila tertulis pada teks sumber.\n"
        "- Jika pertanyaan memakai nama sapaan, gelar, atau nama lain dari tokoh pada passage konteks, "
        "hubungkan secara akurat selama bukti tertulis di passage.\n"
        "- Salin kutipan kalimat atau frasa yang PERSIS SAMA (verbatim) dari passage terpilih ke field `evidence`.\n"
        "- Jika passage tidak memuat bukti yang cukup, kembalikan `found`: false serta `answer`, `passage_id`, dan `evidence` bernilai null.\n"
        "- Kembalikan HANYA objek JSON valid tanpa teks tambahan dengan format:\n"
        '{"found": true/false, "answer": "..." atau null, "passage_id": "..." atau null, "evidence": "..." atau null, "reason": "..." atau null}\n\n'
        f"Pertanyaan: {question}\n\n"
        f"Passage Konteks:\n{passages_block}\n"
    )


def _retry_wait_seconds(error: urllib.error.HTTPError, attempt: int, base_delay: float) -> float:
    """Hitung jeda tunggu sebelum mengulang permintaan HTTP 429/503."""
    retry_after = error.headers.get("Retry-After") if error.headers else None
    if retry_after:
        try:
            parsed = float(retry_after)
            if parsed > 0:
                return parsed
        except ValueError:
            pass
    return base_delay * (attempt + 1)


def _post_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    timeout: float,
    *,
    max_retries: int = 0,
    retry_delay: float = 5.0,
) -> dict[str, Any]:
    """Kirim permintaan HTTP POST JSON dengan User-Agent standar dan retry untuk HTTP 429/503."""
    data = json.dumps(payload).encode("utf-8")
    req_headers = {"Content-Type": "application/json", "User-Agent": "Mozilla/5.0", **headers}

    body: str | None = None
    for attempt in range(max_retries + 1):
        request = urllib.request.Request(url, data=data, headers=req_headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                body = response.read().decode("utf-8")
            break
        except urllib.error.HTTPError as error:
            if error.code in (429, 503) and attempt < max_retries:
                wait_seconds = _retry_wait_seconds(error, attempt, retry_delay)
                if wait_seconds > 0:
                    time.sleep(wait_seconds)
                continue
            raise UnavailableError(f"Layanan LLM gagal merespons (HTTP {error.code}).") from error
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            raise UnavailableError("Gagal menghubungi layanan LLM atau koneksi timeout.") from error

    if body is None:
        raise UnavailableError("Layanan LLM tidak mengembalikan respons.")

    try:
        parsed = json.loads(body)
    except json.JSONDecodeError as error:
        raise UnavailableError("Respons API LLM bukan JSON yang valid.") from error
    if not isinstance(parsed, dict):
        raise UnavailableError("Format respons API LLM tidak sesuai.")
    return parsed


def _resolve_provider(dotenv: dict[str, str]) -> str:
    """Tentukan penyedia LLM dari RAG_PROVIDER atau deteksi otomatis variabel konfigurasi."""
    explicit = _get_config("RAG_PROVIDER", dotenv)
    if explicit:
        provider = explicit.lower()
        if provider not in ("gemini", "groq", "openai", "ollama"):
            raise UnavailableError(f"RAG_PROVIDER '{explicit}' tidak dikenali.")
        return provider
    if _get_config("GEMINI_API_KEY", dotenv):
        return "gemini"
    if _get_config("GROQ_API_KEY", dotenv):
        return "groq"
    if _get_config("OPENAI_API_KEY", dotenv):
        return "openai"
    if _get_config("OLLAMA_MODEL", dotenv):
        return "ollama"
    raise UnavailableError(
        "Konfigurasi LLM belum diatur. Set GEMINI_API_KEY, GROQ_API_KEY, "
        "OPENAI_API_KEY, atau OLLAMA_MODEL (bisa melalui file .env)."
    )


def _resolve_model(provider: str, dotenv: dict[str, str]) -> str:
    """Tentukan nama model untuk provider terpilih (prioritas variabel per-provider lalu RAG_MODEL)."""
    model_override = _get_config("RAG_MODEL", dotenv) or _get_config("LLM_MODEL", dotenv)
    if provider == "gemini":
        return _get_config("GEMINI_MODEL", dotenv) or model_override or _DEFAULT_MODELS["gemini"]
    if provider == "groq":
        return _get_config("GROQ_MODEL", dotenv) or model_override or _DEFAULT_MODELS["groq"]
    if provider == "openai":
        return _get_config("OPENAI_MODEL", dotenv) or model_override or _DEFAULT_MODELS["openai"]
    model = _get_config("OLLAMA_MODEL", dotenv) or model_override
    if not model:
        raise UnavailableError("OLLAMA_MODEL belum diatur.")
    return model


def get_active_model() -> tuple[str, str]:
    """Kembalikan pasangan (provider, model) yang sedang aktif dari konfigurasi."""
    dotenv = _load_dotenv()
    provider = _resolve_provider(dotenv)
    return provider, _resolve_model(provider, dotenv)


def call_llm(prompt: str, timeout: float = 30.0) -> str:
    """Panggil LLM tanpa dependensi eksternal melalui REST API penyedia yang dikonfigurasi."""
    dotenv = _load_dotenv()
    provider = _resolve_provider(dotenv)
    timeout_raw = _get_config("RAG_TIMEOUT", dotenv)
    if timeout_raw:
        try:
            timeout = float(timeout_raw)
        except ValueError as error:
            raise UnavailableError("Nilai RAG_TIMEOUT harus berupa angka.") from error

    max_retries = 2
    retries_raw = _get_config("RAG_MAX_RETRIES", dotenv)
    if retries_raw is not None:
        try:
            max_retries = int(retries_raw)
            if max_retries < 0:
                raise ValueError("negatif")
        except ValueError as error:
            raise UnavailableError("Nilai RAG_MAX_RETRIES harus berupa bilangan bulat >= 0.") from error

    retry_delay = 5.0
    delay_raw = _get_config("RAG_RETRY_DELAY", dotenv)
    if delay_raw is not None:
        try:
            retry_delay = float(delay_raw)
            if retry_delay < 0:
                raise ValueError("negatif")
        except ValueError as error:
            raise UnavailableError("Nilai RAG_RETRY_DELAY harus berupa angka >= 0.") from error

    model = _resolve_model(provider, dotenv)

    if provider == "gemini":
        api_key = _get_config("GEMINI_API_KEY", dotenv)
        if not api_key:
            raise UnavailableError("GEMINI_API_KEY belum diatur.")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.0, "responseMimeType": "application/json"},
        }
        data = _post_json(
            url, payload, {"x-goog-api-key": api_key}, timeout,
            max_retries=max_retries, retry_delay=retry_delay,
        )
        try:
            return data["candidates"][0]["content"]["parts"][0]["text"]
        except (KeyError, IndexError, TypeError) as error:
            raise UnavailableError("Struktur respons Gemini tidak berisi teks jawaban.") from error

    if provider in ("groq", "openai"):
        if provider == "groq":
            api_key = _get_config("GROQ_API_KEY", dotenv)
            default_url = "https://api.groq.com/openai/v1/chat/completions"
            url = _get_config("GROQ_BASE_URL", dotenv) or _get_config("LLM_BASE_URL", dotenv) or default_url
        else:
            api_key = _get_config("OPENAI_API_KEY", dotenv)
            default_url = "https://api.openai.com/v1/chat/completions"
            url = _get_config("OPENAI_BASE_URL", dotenv) or _get_config("LLM_BASE_URL", dotenv) or default_url
        if not api_key:
            raise UnavailableError(f"{provider.upper()}_API_KEY belum diatur.")
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
        }
        data = _post_json(
            url, payload, {"Authorization": f"Bearer {api_key}"}, timeout,
            max_retries=max_retries, retry_delay=retry_delay,
        )
        try:
            return data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as error:
            raise UnavailableError(f"Struktur respons {provider} tidak berisi teks jawaban.") from error

    # provider == "ollama"
    base_url = (_get_config("OLLAMA_BASE_URL", dotenv) or "http://localhost:11434").rstrip("/")
    url = f"{base_url}/api/generate"
    payload = {
        "model": model,
        "prompt": prompt,
        "format": "json",
        "stream": False,
        "options": {"temperature": 0.0},
    }
    data = _post_json(url, payload, {}, timeout, max_retries=max_retries, retry_delay=retry_delay)
    text = data.get("response")
    if not isinstance(text, str) or not text.strip():
        raise UnavailableError("Struktur respons Ollama tidak berisi teks jawaban.")
    return text


def parse_llm_response(raw_text: str) -> dict[str, Any]:
    """Ekstrak dan parse objek JSON dari keluaran mentah LLM."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise UnavailableError("Respons LLM kosong atau bukan JSON yang valid.")
    cleaned = raw_text.strip()
    fence_match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        obj_match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not obj_match:
            raise UnavailableError("Respons LLM kosong atau bukan JSON yang valid.")
        try:
            parsed = json.loads(obj_match.group(0))
        except json.JSONDecodeError as error:
            raise UnavailableError("Respons LLM kosong atau bukan JSON yang valid.") from error

    if not isinstance(parsed, dict):
        raise UnavailableError("Respons LLM kosong atau bukan JSON yang valid.")
    if not _REQUIRED_LLM_KEYS.issubset(parsed) or not isinstance(parsed["found"], bool):
        raise UnavailableError(
            "Format JSON dari LLM tidak lengkap (wajib memuat found bertipe boolean, answer, passage_id, dan evidence)."
        )
    if parsed["found"] is True:
        raw_ans = parsed.get("answer")
        if not isinstance(raw_ans, str) or not raw_ans.strip():
            raise UnavailableError(
                "Format JSON dari LLM tidak konsisten: found bernilai true tetapi answer kosong atau null."
            )
    return parsed


def _match_whitespace_collapsed(evidence: str, text: str) -> str | None:
    """Cari substring persis di passage meski LLM mengubah spasi atau baris baru."""
    tokens = evidence.split()
    if not tokens:
        return None
    pattern = r"\s+".join(re.escape(token) for token in tokens)
    match = re.search(pattern, text)
    return match.group(0) if match else None


def _ends_with_abbreviation(chunk: str) -> bool:
    """Deteksi akhiran singkatan/inisial (mis. Drs., R. A., C.W.) agar tidak memecah kalimat."""
    stripped = chunk.rstrip()
    if not stripped:
        return False
    last = stripped.rsplit(None, 1)[-1]
    return bool(re.fullmatch(r"(?:[A-Za-z]\.)+", last)) or last.rstrip(".").casefold() in _ABBREVIATIONS


def _split_sentences_preserve(text: str) -> list[str]:
    """Pecah passage menjadi potongan kalimat verbatim tanpa memutus singkatan/inisial."""
    spans: list[tuple[int, int]] = []
    for match in re.finditer(r"[^.!?\n]+(?:[.!?]+|$)", text):
        start, end = match.start(), match.end()
        if not text[start:end].strip():
            continue
        if spans and _ends_with_abbreviation(text[spans[-1][0]:spans[-1][1]]):
            spans[-1] = (spans[-1][0], end)
        else:
            spans.append((start, end))
    return [text[start:end].strip() for start, end in spans if text[start:end].strip()]


def _resolve_passage_and_evidence(
    passages: list[RetrievedPassage],
    passage_id: Any,
    evidence: Any,
    answer: str,
) -> tuple[RetrievedPassage | None, str | None, bool, str | None]:
    """Cocokkan ID passage dan pastikan kutipan bukti ada persis di dalam passage."""
    pid = passage_id.strip() if isinstance(passage_id, str) else ""
    ev = evidence.strip() if isinstance(evidence, str) else ""

    passage = next((p for p in passages if p["passage_id"] == pid), None) if pid else None
    if passage is None and ev:
        passage = next((p for p in passages if ev in p["text"]), None)
    if passage is None:
        return None, None, False, "ID passage dari LLM tidak ada pada hasil retrieval."

    text = passage["text"]
    if ev and ev in text:
        return passage, ev, True, None

    if ev:
        collapsed = _match_whitespace_collapsed(ev, text)
        if collapsed is not None:
            return passage, collapsed, True, None

    answer_lower = answer.lower()
    for sentence in _split_sentences_preserve(text):
        if answer_lower in sentence.lower():
            return (
                passage,
                sentence,
                False,
                "Kutipan LLM tidak persis sama dengan teks passage; kalimat bukti dicocokkan ulang dan perlu ditinjau.",
            )

    return None, None, False, "Kutipan bukti LLM tidak ditemukan pada passage sumber."


def _fallback_check_answer_type(answer: str, answer_type: AnswerType) -> bool | None:
    """Pemeriksaan tipe sederhana saat check_answer.py (Orang 3) belum tersedia."""
    text = answer.strip()
    if not text:
        return False
    lower = text.lower()
    if answer_type == "DATE":
        if re.search(r"\b\d{4}\b", text) or re.search(r"\b\d{1,2}[-/]\d{1,2}[-/]\d{2,4}\b", text):
            return True
        if any(month in lower for month in _MONTH_NAMES):
            return True
        return False
    if answer_type == "NUMBER":
        if re.search(r"\d", text):
            return True
        tokens = set(re.findall(r"\w+", lower))
        if tokens & _NUMBER_WORDS:
            return True
        return False
    return True


def _verify_answer_type(answer: str, answer_type: AnswerType) -> tuple[bool | None, str | None]:
    """Gunakan check_answer_type milik Orang 3 dengan fallback bila modul/dependensi belum siap."""
    try:
        from .check_answer import check_answer_type

        verdict = check_answer_type(answer, answer_type)
    except (UnavailableError, ImportError):
        verdict = _fallback_check_answer_type(answer, answer_type)

    if verdict is False:
        return False, f"Tipe jawaban '{answer}' belum sesuai dengan ekspektasi {answer_type}."
    if verdict is None:
        return None, f"Kesesuaian tipe jawaban dengan {answer_type} perlu ditinjau."
    return True, None


def _check_date_number_consistency(answer: str, evidence: str) -> bool:
    """Pastikan angka, bulan, dan kesatuan tanggal pada jawaban cocok dengan kutipan bukti."""
    answer_full_dates = {
        (int(day), month.lower(), year)
        for day, month, year in _FULL_DATE_RE.findall(answer)
    }
    if answer_full_dates:
        evidence_full_dates = {
            (int(day), month.lower(), year)
            for day, month, year in _FULL_DATE_RE.findall(evidence)
        }
        if not answer_full_dates.issubset(evidence_full_dates):
            return False

    answer_month_years = {
        (month.lower(), year)
        for month, year in _MONTH_YEAR_RE.findall(answer)
    }
    if answer_month_years:
        evidence_month_years = {
            (month.lower(), year)
            for month, year in _MONTH_YEAR_RE.findall(evidence)
        }
        if not answer_month_years.issubset(evidence_month_years):
            return False

    answer_day_months = {
        (int(day), month.lower())
        for day, month in _DAY_MONTH_RE.findall(answer)
    }
    if answer_day_months:
        evidence_day_months = {
            (int(day), month.lower())
            for day, month in _DAY_MONTH_RE.findall(evidence)
        }
        if not answer_day_months.issubset(evidence_day_months):
            return False

    answer_numeric_dates = {
        (int(part1), int(part2), year)
        for part1, part2, year in _NUMERIC_DATE_RE.findall(answer)
    }
    if answer_numeric_dates:
        evidence_numeric_dates = {
            (int(part1), int(part2), year)
            for part1, part2, year in _NUMERIC_DATE_RE.findall(evidence)
        }
        if not answer_numeric_dates.issubset(evidence_numeric_dates):
            return False

    answer_num_units = {
        (num, unit.lower())
        for num, unit in _NUMBER_UNIT_RE.findall(answer)
    }
    if answer_num_units:
        evidence_num_units = {
            (num, unit.lower())
            for num, unit in _NUMBER_UNIT_RE.findall(evidence)
        }
        if not answer_num_units.issubset(evidence_num_units):
            return False

    answer_nums = re.findall(r"\d+", answer)
    if answer_nums:
        evidence_nums = set(re.findall(r"\d+", evidence))
        if any(num not in evidence_nums for num in answer_nums):
            return False

    answer_months = _MONTH_RE.findall(answer.lower())
    if answer_months:
        evidence_months = set(_MONTH_RE.findall(evidence.lower()))
        if any(month not in evidence_months for month in answer_months):
            return False

    return True


def _normalize_phrase(text: str) -> str:
    """Normalisasi teks menjadi deretan token huruf kecil tanpa tanda baca untuk cek frasa."""
    return " ".join(re.findall(r"\w+", text.lower()))


def _check_answer_support(answer: str, evidence: str, passage_text: str = "") -> bool:
    """Pastikan frasa jawaban muncul utuh berurutan di dalam kutipan bukti yang dipilih."""
    del passage_text
    norm_answer = _normalize_phrase(answer)
    norm_evidence = _normalize_phrase(evidence)
    if not norm_answer or not norm_evidence:
        return False
    return f" {norm_answer} " in f" {norm_evidence} "


def _is_not_found_answer(found_flag: Any, answer_text: str | None) -> bool:
    if found_flag is False:
        return True
    if not answer_text:
        return True
    lowered = answer_text.strip().lower()
    return lowered.startswith("tidak ditemukan") or lowered.startswith("jawaban tidak ditemukan")


def rag_answer(
    question: str,
    passages: list[RetrievedPassage],
    q_info: QuestionInfo,
    *,
    llm_caller: Callable[[str], str] | None = None,
) -> Answer:
    """Terima passage retrieval dan analisis pertanyaan, lalu kembalikan jawaban dan bukti."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Pertanyaan tidak boleh kosong.")
    if not passages:
        return {
            "status": "not_found",
            "answer": None,
            "passage_id": None,
            "evidence": None,
            "note": "Tidak ada passage hasil retrieval.",
        }

    prompt = build_prompt(question.strip(), passages, q_info)
    caller = call_llm if llm_caller is None else llm_caller
    raw_response = caller(prompt)
    parsed = parse_llm_response(raw_response)

    raw_answer = parsed.get("answer")
    answer_text = raw_answer.strip() if isinstance(raw_answer, str) and raw_answer.strip() else None
    raw_reason = parsed.get("reason")
    reason_note = raw_reason.strip() if isinstance(raw_reason, str) and raw_reason.strip() else None

    if _is_not_found_answer(parsed.get("found"), answer_text):
        return {
            "status": "not_found",
            "answer": None,
            "passage_id": None,
            "evidence": None,
            "note": reason_note or "Bukti tidak mencukupi pada passage retrieval.",
        }

    assert answer_text is not None
    passage, evidence, exact_quote, ground_note = _resolve_passage_and_evidence(
        passages, parsed.get("passage_id"), parsed.get("evidence"), answer_text
    )
    if passage is None or evidence is None:
        return {
            "status": "not_found",
            "answer": None,
            "passage_id": None,
            "evidence": None,
            "note": ground_note,
        }

    notes: list[str] = []
    if ground_note:
        notes.append(ground_note)

    answer_type: AnswerType = q_info.get("answer_type", "OTHER")
    type_ok, type_note = _verify_answer_type(answer_text, answer_type)
    if type_note:
        notes.append(type_note)

    date_num_ok = _check_date_number_consistency(answer_text, evidence)
    if not date_num_ok:
        notes.append("Angka atau tanggal pada jawaban tidak cocok dengan kutipan bukti.")

    supported = _check_answer_support(answer_text, evidence, passage["text"])
    if not supported and date_num_ok:
        notes.append("Jawaban tidak didukung secara langsung oleh kutipan bukti yang dipilih.")

    needs_review = (not exact_quote) or (type_ok is not True) or (not date_num_ok) or (not supported)
    return {
        "status": "needs_review" if needs_review else "answered",
        "answer": answer_text,
        "passage_id": passage["passage_id"],
        "evidence": evidence,
        "note": " ".join(notes) if notes else None,
    }
