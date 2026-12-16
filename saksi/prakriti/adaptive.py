"""Adaptive selection over the reviewed battery; hosted LLM only selects/phrases."""
from __future__ import annotations

import json
import os
from collections import Counter
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from . import battery, scoring

DOSHAS = {"V": battery.VATA, "P": battery.PITTA, "K": battery.KAPHA}
ITEMS = battery.ITEMS


def _valid_answers(answers: dict) -> dict[str, float]:
    clean = {}
    for iid, value in answers.items():
        if iid not in ITEMS or isinstance(value, bool):
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        maximum = 2 if iid.startswith("V") else 4
        if 0 <= number <= maximum:
            clean[iid] = number
    return clean


def _candidates(answers: dict[str, float], skipped: set[str]) -> list[tuple]:
    counts = Counter(iid[0] for iid in answers)
    domains = Counter((iid[0], ITEMS[iid][1]) for iid in answers)
    # Select from the least-covered doṣa and domain, with answer-dependent
    # preference for the two leading doṣas once minimum coverage is reached.
    result = scoring.score(answers)
    ranking = sorted(result.share_pct, key=result.share_pct.get, reverse=True)
    lead = set(ranking[:2]) if len(answers) >= 30 else set()
    pool = [item for item in ITEMS.values() if item[0] not in answers and item[0] not in skipped]
    return sorted(pool, key=lambda item: (
        counts[item[0][0]],
        domains[(item[0][0], item[1])],
        0 if item[0][0] in lead else 1,
        item[0],
    ))[:12]


NVIDIA_STATUS = "not configured: NVIDIA_API_KEY is not set"


def _nvidia_question(candidates: list[tuple], answers: dict[str, float], language: str) -> tuple[str, str] | None:
    global NVIDIA_STATUS
    key = os.environ.get("NVIDIA_API_KEY")
    if not key:
        NVIDIA_STATUS = "not configured: NVIDIA_API_KEY is not set"
        return None
    safe_language = language if language in {"English", "Hindi", "Hinglish"} else "English"
    recent = list(answers.items())[-8:]
    prompt = (
        "You are selecting the next question from an approved Ayurveda Prakriti instrument. "
        "Return only JSON with question_id and wording. Select one listed ID. Keep its meaning, "
        "time frame, and response scale unchanged. Ask one neutral question in " + safe_language + ". "
        "Do not diagnose, advise treatment, or add a new symptom. "
        "Candidates: " + json.dumps([{"id": i, "question": q, "scale": 2 if i.startswith("V") else 4}
                                    for i, _, q, _ in candidates], ensure_ascii=False) +
        ". Recent answer IDs and scores: " + json.dumps(recent)
    )
    payload = {"model": os.environ.get("NVIDIA_QUESTION_MODEL", "minimaxai/minimax-m3.1-flash"),
               "messages": [{"role": "user", "content": prompt}],
               "max_tokens": 512, "temperature": 0, "reasoning_effort": "low", "stream": False}
    request = Request("https://integrate.api.nvidia.com/v1/chat/completions",
                      data=json.dumps(payload).encode("utf-8"),
                      headers={"Authorization": "Bearer " + key,
                               "Content-Type": "application/json", "Accept": "application/json"})
    try:
        with urlopen(request, timeout=20) as response:
            content = (json.load(response)["choices"][0]["message"].get("content") or "").strip()
        if content.startswith("```"):
            content = content.strip("`").removeprefix("json").strip()
        data = json.loads(content)
        iid, wording = data.get("question_id"), data.get("wording")
        if iid not in {item[0] for item in candidates} or not isinstance(wording, str):
            NVIDIA_STATUS = "rejected: model did not pick a listed question"
            return None
        wording = wording.strip()
        if not 12 <= len(wording) <= 300 or any(x in wording.lower() for x in ("diagnos", "treatment", "medicine")):
            NVIDIA_STATUS = "rejected: wording failed the safety check"
            return None
        NVIDIA_STATUS = "ok"
        return iid, wording
    except HTTPError as e:  # wrong key (401/403), unknown model (404), bad parameter (400)
        detail = e.read().decode("utf-8", "replace")[:200] if hasattr(e, "read") else ""
        NVIDIA_STATUS = f"error: HTTP {e.code} {detail}".strip()
        return None
    except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError) as e:
        NVIDIA_STATUS = f"error: {type(e).__name__}: {str(e)[:160]}"
        return None


def next_question(answers: dict, skipped: list[str] | None = None, language: str = "English") -> dict:
    clean = _valid_answers(answers)
    skip = set(skipped or []) & ITEMS.keys()
    result = scoring.score(clean)
    candidates = _candidates(clean, skip)
    finished = result.answered >= 90 and result.classification not in {"Insufficient", "Unclassified"}
    if finished or not candidates:
        return {"done": True, "answered": result.answered, "provisional": result.provisional,
                "reason": "Enough balanced answers for a provisional result" if finished else "No questions remain"}
    chosen = _nvidia_question(candidates, clean, language)
    iid = chosen[0] if chosen else candidates[0][0]
    item = ITEMS[iid]
    return {"done": False, "answered": result.answered, "id": iid,
            "question": chosen[1] if chosen else item[2],
            "original_question": item[2], "domain": item[1],
            "domain_name": (battery.VATA_DOMAINS if iid.startswith("V") else battery.PK_DOMAINS)[item[1]],
            "scale": 2 if iid.startswith("V") else 4,
            "source": "nvidia" if chosen else "local", "nvidia_status": NVIDIA_STATUS, "provisional": True}
