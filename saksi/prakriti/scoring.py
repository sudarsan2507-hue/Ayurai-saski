"""Pre-intake triage gate + 180-item Prakṛti scoring and classification.

Cut-offs are the annex's provisional ones (Relative Tridoṣa share, V%+P%+K%=100):
  Ekadoṣaja : top ≥ 50% and leads second by ≥ 15 points
  Dvandvaja : top two ≥ 75% and gap between them < 15 points
  Samadoṣaja: all three within 28–38% (spread ≤ 10)
Profiles matching none of these are returned as UNCLASSIFIED for the Vaidya
(the annex rules leave gaps, e.g. 48/27/25).

Known instrument mismatch: the Vata annex is 0–2 / 7 domains / max 120 while
Pitta & Kapha are 0–4 / 6 domains / max 240. Vata is rescaled ×2 to /240 so the
composite formula works, and the result carries a flag saying so.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .battery import KAPHA, PITTA, VATA, VATA_SCALE, PK_SCALE, VATA_DOMAINS, PK_DOMAINS

# Triage: any "yes" means a temporary state may contaminate the lifelong baseline.
TRIAGE_CONFOUNDERS = {
    "acute_illness": "Acute illness in the last 2 weeks",
    "endocrine": "Thyroid or other endocrine disorder",
    "corticosteroids": "Corticosteroids",
    "beta_blockers": "Beta-blockers",
    "antidepressants": "Antidepressants",
    "chemotherapy": "Chemotherapy",
    "pregnancy": "Pregnancy",
    "diet_shift": "Major recent change in diet",
    "new_medication": "New or changed medication recently",
    "location_change": "Recent move or major change in climate/location",
}


@dataclass
class TriageResult:
    cleared: bool
    confounders: list[str]
    recording_quality_ok: bool
    note: str


def triage(answers: dict[str, bool], recording_quality_ok: bool = True) -> TriageResult:
    hits = [TRIAGE_CONFOUNDERS[k] for k, v in answers.items() if v and k in TRIAGE_CONFOUNDERS]
    cleared = not hits and recording_quality_ok
    note = ("Cleared: lifelong baseline can be recorded." if cleared else
            "Not cleared: Prakṛti is recorded as PROVISIONAL; confounders are passed to Vikṛti analysis.")
    return TriageResult(cleared, hits, recording_quality_ok, note)


@dataclass
class PrakritiResult:
    raw: dict[str, float]
    raw_max: dict[str, float]
    intensity_pct: dict[str, float]
    share_pct: dict[str, float]
    domains: dict[str, dict[int, float]]
    classification: str
    label: str
    answered: int
    flags: list[str] = field(default_factory=list)
    provisional: bool = False
    domain_detail: dict[str, list[dict]] = field(default_factory=dict)


def _module(items, answers, lo_hi):
    lo, hi = lo_hi
    dom: dict[int, float] = {}
    n = 0
    for iid, d, *_ in items:
        if iid in answers and answers[iid] is not None:
            v = max(lo, min(hi, float(answers[iid])))
            dom[d] = dom.get(d, 0) + v
            n += 1
    return dom, n


MIN_DOMAIN_ITEMS = 3  # fewer answered items than this: the domain mean is shown but marked unreliable


def domain_detail(items, answers, lo_hi, names) -> list[dict]:
    """Per-domain mean intensity: mean answer / scale maximum, as a percentage.
    Using the mean of answered items (not the sum) keeps Vata (0-2, 7 domains) and
    Pitta/Kapha (0-4, 6 domains) on one 0-100 scale and is not inflated by how many
    items a domain happens to have."""
    lo, hi = lo_hi
    out = []
    for d, name in names.items():
        ids = [i for i, dd, *_ in items if dd == d]
        vals = [max(lo, min(hi, float(answers[i]))) for i in ids if answers.get(i) is not None]
        out.append({"domain": d, "name": name, "items": len(ids), "answered": len(vals),
                    "intensity_pct": round(100 * sum(vals) / (len(vals) * hi), 1) if vals else None,
                    "reliable": len(vals) >= MIN_DOMAIN_ITEMS})
    return out


def classify(share: dict[str, float]) -> tuple[str, str]:
    order = sorted(share, key=share.get, reverse=True)
    a, b, c = (share[k] for k in order)
    name = {"V": "Vāta", "P": "Pitta", "K": "Kapha"}
    if all(28 <= v <= 38 for v in share.values()) and a - c <= 10:
        return "Samadoṣaja", "Sama (Tridoṣa balanced)"
    if a >= 50 and a - b >= 15:
        return "Ekadoṣaja", f"{name[order[0]]}-pradhāna"
    if a + b >= 75 and a - b < 15:
        return "Dvandvaja", f"{name[order[0]]}–{name[order[1]]}"
    return "Unclassified", f"No annex rule matched ({order[0]} {a:.0f} / {order[1]} {b:.0f} / {order[2]} {c:.0f}); Vaidya to decide"


def score(answers: dict[str, float], triage_result: TriageResult | None = None) -> PrakritiResult:
    flags = []
    vd, vn = _module(VATA, answers, VATA_SCALE)
    pd, pn = _module(PITTA, answers, PK_SCALE)
    kd, kn = _module(KAPHA, answers, PK_SCALE)
    raw = {"V": sum(vd.values()) * 2 * (60 / vn) if vn else 0.0,
           "P": sum(pd.values()) * (60 / pn) if pn else 0.0,
           "K": sum(kd.values()) * (60 / kn) if kn else 0.0}
    flags.append("Vata module is 0–2 / 7 domains in the annex; rescaled ×2 to /240. "
                 "Per-domain comparison with Pitta/Kapha is not valid until Vata is reissued on 0–4 / 6×10.")
    answered = vn + pn + kn
    if answered < 180:
        flags.append(f"{180 - answered} of 180 items unanswered; module scores extrapolated from answered items. Partial results are provisional.")
    raw_max = {"V": 240.0, "P": 240.0, "K": 240.0}
    intensity = {k: round(100 * raw[k] / raw_max[k], 1) for k in raw}
    tot = sum(raw.values()) or 1.0
    share = {k: round(100 * raw[k] / tot, 1) for k in raw}
    cls, label = classify(share)
    if answered < 90 or min(vn, pn, kn) < 20 or min(len(vd), len(pd), len(kd)) < 4:
        cls, label = "Insufficient", f"{answered}/180 answered; need ≥ 90, at least 20 per doṣa and 4 domains each for a provisional classification"
    provisional = answered < 180 or bool(triage_result and not triage_result.cleared)
    if triage_result and not triage_result.cleared:
        flags.append("Triage not cleared (" + ", ".join(triage_result.confounders) + "): Prakṛti is provisional.")
    detail = {"V": domain_detail(VATA, answers, VATA_SCALE, VATA_DOMAINS),
              "P": domain_detail(PITTA, answers, PK_SCALE, PK_DOMAINS),
              "K": domain_detail(KAPHA, answers, PK_SCALE, PK_DOMAINS)}
    return PrakritiResult(raw, raw_max, intensity, share, {"V": vd, "P": pd, "K": kd},
                          cls, label, answered, flags, provisional, detail)
