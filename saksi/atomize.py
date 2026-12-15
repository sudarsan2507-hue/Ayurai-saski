"""Decompose model sentences into atomic claims (proposal §5, step 1).

MiniCheck verifies atomic facts well and compound sentences badly (a sentence
listing four dūṣyas spread over three verses fails as a whole). Each sentence is
split into one claim per entity it asserts, using the KG's vocabulary for
Doṣa / Dūṣya / Srotas and list-splitting for Nidāna / Rūpa. Atomic claims keep
their parent sentence index and its citations.
"""
from __future__ import annotations

import re

DOSHA = {"vāta": ["vata", "vāta", "vayu", "vāyu", "anila", "marut"], "pitta": ["pitta"],
         "kapha": ["kapha", "shleshma", "śleṣma", "sleshma"]}
DUSHYA = {"rasa": [r"rasa\b", "plasma"], "rakta": ["rakta", "blood", "asra", "śoṇita", "shonita"],
          "māṃsa": ["mamsa", "māṃsa", "muscle", "flesh"], "medas": ["meda", "medo", "medas", r"\bfat\b", "adipose"],
          "asthi": ["asthi", "bone"], "majjā": ["majja", "majjā", "marrow"], "śukra": ["shukra", "śukra", "semen"],
          "kleda": ["kleda"], "sveda": ["sweda", "sveda", "sweat"], "mūtra": ["mutra", "mūtra", "urine"],
          "ojas": ["ojas"], "tvak": ["tvak", "skin"], "lasīkā": ["lasika", "lasīkā", "lymph"]}
ENGLISH = {"rasa": "plasma", "rakta": "blood", "māṃsa": "flesh", "medas": "fat", "asthi": "bone", "majjā": "marrow",
           "śukra": "semen", "kleda": "body moisture", "sveda": "sweat", "mūtra": "urine", "ojas": "vital essence",
           "tvak": "skin", "lasīkā": "lymph"}
ROLE_KEYS = [("nidana", r"nid[aā]na|cause|caus|etiolog|due to"), ("dosha", r"do[sṣ]h?a\b"),
             ("dushya", r"d[uū][sṣ]h?ya|dh[aā]tu"), ("srotas", r"srot|srut|channel"),
             ("agni", r"agni|digest"), ("rupa", r"r[uū]pa|symptom|feature|sign")]


def role_of(text: str) -> str | None:
    head = text.split(":", 1)[0].lower() if ":" in text[:30] else text.lower()[:60]
    for role, pat in ROLE_KEYS:
        if re.search(pat, head):
            return role
    return None


def _found(text: str, vocab: dict) -> list[str]:
    t = text.lower()
    return [k for k, pats in vocab.items() if any(re.search(p, t) for p in pats)]


def _list_items(body: str) -> list[str]:
    body = re.split(r"\b(leading to|resulting in|which (cause|lead)s?|causing)\b", body)[0]
    # keep the ")" on the left item so a term's English gloss is not split away
    parts = re.split(r"(?<=\))\s*,\s*|(?<=\))\s+and\s+|;\s*", body) if ")" in body else re.split(r",\s*(?:and\s+)?|\s+and\s+", body)
    items = []
    for p in parts:
        # strip the trailing connective tail first ("… are the causes", "… may be involved")
        p = re.sub(r"\s*\b(are|is|was|were|being|may be|can be)\b[^()]*\b(cause|causes|nidana|etiolog\w*|involved|responsible|factors?|features?|signs?|symptoms?|rupa|manifest\w*)\b.*$", "", p, flags=re.I)
        # a single Sanskrit term with an English gloss, e.g. "Visamasana (irregular eating)":
        # use the plain-English gloss, which reads naturally and matches the verse text better.
        m = re.search(r"\(([^)]*[a-z]{3}[^)]*)\)", p)
        bare = re.sub(r"\([^)]*\)?", "", p)
        if m and len(re.findall(r"[A-Za-z]{3,}", bare)) <= 1 and len(re.findall(r"[A-Za-z]{3,}", m.group(1))) >= 2:
            p = m.group(1)
        else:
            p = bare
        p = re.sub(r"\s+", " ", p).strip(" .,:")
        p = re.sub(r"^(excessive intake of|intake of|excess(ive)?|and|both|the)\s+", lambda m: m.group(0) if m.group(0).lower().startswith("excess") else "", p, flags=re.I)
        p = p.strip(" .,:")
        if re.fullmatch(r"(the )?(causes?|nidana|etiolog\w*|factors?|features?|signs?|symptoms?)", p, flags=re.I):
            continue
        words = len(re.findall(r"[A-Za-z]{3,}", p))
        if words >= 2 or (words == 1 and len(p) >= 6 and " " not in p.strip()):
            items.append(p)
    return items


def atomize(text: str, vyadhi: str) -> list[str]:
    if ":" not in text[:30]:
        return [text]  # only decompose labelled lines ("Dushya: …"); free prose stays whole
    role = role_of(text)
    body = text.split(":", 1)[1] if ":" in text[:30] else text
    vy = vyadhi
    out: list[str] = []
    if role == "dosha":
        out = [f"{vy} involves {d.title()}." for d in _found(body, DOSHA)]
    elif role == "dushya":
        out = [f"In {vy}, {d.title()} ({ENGLISH.get(d, d)}) is involved." for d in _found(body, DUSHYA)]
    elif role == "srotas":
        sro = re.findall(r"([A-Za-zāīūṛṃḥśṣṇñṅṭḍ]+)\s*-?\s*vaha", body, flags=re.I)
        out = [f"The {s.lower()}vaha srotas is affected in {vy}." for s in dict.fromkeys(sro)]
    elif role == "nidana":
        out = [f"{it[0].upper() + it[1:]} causes {vy}." for it in _list_items(body)]
    elif role == "rupa":
        out = [f"{it[0].upper() + it[1:]} is a feature of {vy}." for it in _list_items(body)]
    return out or [text]


def atomize_claims(claims: list[dict], vyadhi: str) -> list[dict]:
    out = []
    for i, c in enumerate(claims):
        for a in atomize(c["text"], vyadhi):
            out.append({"text": a, "cites": c["cites"], "raw": c.get("raw", ""), "parent": i,
                        "parent_text": c["text"], "role": role_of(c["text"])})
    return out
