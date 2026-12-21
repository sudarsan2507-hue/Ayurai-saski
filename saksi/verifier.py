"""Śloka-attested verification with MiniCheck-Flan-T5-Large (770M NLI).

For each atomic claim:
  1. every cited verse ID must exist in the corpus  -> else INVENTED_CITATION
  2. MiniCheck P(supported | verse gloss + IAST)    -> ≥ τ: ATTESTED (solid edge)
  3. otherwise one corrective re-retrieval; if a different verse supports it,
     the citation is corrected (RE-CITED), else UNATTESTED (red dashed edge)
A section with < 60% attested claims is withheld ("consult Vaidya").
"""
from __future__ import annotations

import re
import os
import json
from urllib.request import Request, urlopen
from dataclasses import dataclass, field, asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = Path(os.environ.get("SAKSI_MODELS_DIR", ROOT / "models"))
MC = MODELS / "MiniCheck-Flan-T5-Large"
TAU = 0.5
SECTION_MIN = 0.60


@dataclass
class ClaimResult:
    text: str
    cited: list[str]
    status: str           # ATTESTED | RECITED | UNATTESTED | INVENTED_CITATION | MISQUOTED | NO_CITATION (+ →RECITED)
    best_id: str | None
    prob: float
    checked: list[dict] = field(default_factory=list)
    parent: int | None = None
    parent_text: str | None = None
    role: str | None = None
    source_review_status: str | None = None


def _cpu_dtype(torch):
    """bfloat16 only where the CPU computes it natively (AVX-512 BF16 / AMX).
    Elsewhere PyTorch emulates it and MiniCheck runs several times slower, so use
    float32. Override with SAKSI_MINICHECK_DTYPE=bfloat16|float32."""
    forced = os.environ.get("SAKSI_MINICHECK_DTYPE")
    if forced:
        return getattr(torch, forced)
    try:
        flags = Path("/proc/cpuinfo").read_text()
    except OSError:
        flags = ""
    return torch.bfloat16 if ("avx512_bf16" in flags or "amx_bf16" in flags) else torch.float32


class MiniCheck:
    def __init__(self):
        import torch
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
        torch.set_num_threads(int(__import__("os").environ.get("SAKSI_THREADS", 4)))
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(str(MC))
        self.device = os.environ.get("SAKSI_MINICHECK_DEVICE", "cpu")
        if self.device.startswith("cuda") and not torch.cuda.is_available():
            self.device = "cpu"  # asked for the GPU, but this torch build cannot see one
        dtype = torch.float16 if self.device.startswith("cuda") else _cpu_dtype(torch)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            str(MC), dtype=dtype, local_files_only=True, low_cpu_mem_usage=True
        ).to(self.device).eval()
        # official MiniCheck-FT5 label tokens: index 3 -> "unsupported", 209 ("▁1") -> "supported"
        self.label_ids = [3, 209]

    def prob(self, document: str, claim: str) -> float:
        # official format (minicheck_web/inference.py): "predict: " + doc + </s> + claim
        x = self.tok("predict: " + document + self.tok.eos_token + claim, return_tensors="pt",
                     truncation=True, max_length=512).to(self.device)
        with self.torch.no_grad():
            out = self.model(**x, decoder_input_ids=self.torch.zeros((1, 1), dtype=self.torch.long, device=self.device))
        logits = out.logits[0, -1, self.label_ids]
        return float(self.torch.softmax(logits, -1)[1])


class MiniCheckProxy:
    """Call a local verifier process; errors fail closed as unsupported."""

    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip("/")

    def ready(self) -> bool:
        try:
            with urlopen(self.base_url + "/health", timeout=3) as response:
                return bool(json.load(response).get("ready"))
        except Exception:
            return False

    def prob(self, document: str, claim: str) -> float:
        payload = json.dumps({"document": document, "claim": claim}).encode("utf-8")
        request = Request(self.base_url + "/prob", data=payload,
                          headers={"Content-Type": "application/json"})
        try:
            with urlopen(request, timeout=60) as response:
                return float(json.load(response)["prob"])
        except Exception:
            return 0.0


# Chapter topics (Aṣṭāṅgahṛdaya standard chapter titles), checked against the verses
# read in this corpus. A verse's meaning depends on its chapter: AH.Ni.13.1 says
# "the doṣas, with pitta predominant…" — it is about Pāṇḍu only because of where it sits.
CHAPTER_TOPIC = {
    "MN.Ni.51": "Amlapitta",
    "AH.Ni.2": "Jvara (fever)", "AH.Ni.4": "Śvāsa (dyspnoea, incl. Tamaka Śvāsa) and hiccup",
    "AH.Ni.7": "Arśas (haemorrhoids)", "AH.Ni.10": "Prameha", "AH.Ni.13": "Pāṇḍu (anaemia), śopha and visarpa",
    "AH.Ni.14": "Kuṣṭha (skin disease), śvitra and worms", "AH.Ni.16": "Vātaśoṇita (Vātarakta)",
    "AH.Ci.1": "treatment of Jvara", "AH.Ci.3": "treatment of Kāsa", "AH.Ci.8": "treatment of Arśas",
    "AH.Ci.12": "treatment of Prameha", "AH.Ci.16": "treatment of Pāṇḍu", "AH.Ci.19": "treatment of Kuṣṭha",
    "AH.Ci.22": "treatment of Vātaśoṇita (Vātarakta)", "AH.Su.3": "seasonal regimen (ṛtucaryā)",
    "AH.Su.7": "food protection and sleep (nidrā)", "AH.Su.14": "lightening and nourishing therapy; obesity (sthaulya) and leanness",
    "AH.Su.18": "emesis and purgation (vamana, virecana)",
}


def chapter_topic(vid: str) -> str | None:
    chap = ".".join(vid.split(".")[:3])
    if chap == "AH.Ni.3":
        try:
            n = int(vid.split(".")[3].split("_")[0])
        except ValueError:
            return None
        return "Raktapitta" if n < 17 else "Kāsa (cough)"
    return CHAPTER_TOPIC.get(chap)


def verse_doc(v: dict, gloss: str | None) -> str:
    t = chapter_topic(v["id"])
    return (f"[Chapter on {t}] " if t else "") + (f"{gloss} " if gloss else "") + f"(Sanskrit: {v['iast']})"


def gloss_doc(vid: str, gloss: dict) -> str:
    t = chapter_topic(vid)
    return (f"[Chapter on {t}] " if t else "") + gloss[vid]


def _norm_iast(t: str) -> str:
    return re.sub(r"[^a-zāīūṛṝḷṃḥśṣṇñṅṭḍ]", "", t.lower())


def misquote(claim_raw: str, verse: dict) -> str | None:
    """If the claim quotes Sanskrit in quotes, the quote must appear in the cited verse."""
    for q in re.findall(r"[\'\"‘“]([^\'\"’”]{12,})[\'\"’”]", claim_raw):
        if not re.search(r"[āīūṛṃḥśṣṇñṅṭḍ]", q):
            continue  # English quote, not a verse quotation
        nq, nv = _norm_iast(q), _norm_iast(verse["iast"])
        grams = {nq[i:i + 6] for i in range(0, max(1, len(nq) - 5))}
        overlap = sum(g in nv for g in grams) / max(1, len(grams))
        if overlap < 0.5:
            return q
    return None


def _content_words(t: str) -> int:
    t = re.sub(r"^[^:]{1,25}:\s*", "", t)  # drop "Dosha:" style labels
    return len(re.findall(r"[A-Za-zāīūṛṃḥśṣṇñṅṭḍ]{3,}", t))


class GlossIndex:
    """Dense index over the English glosses — used for corrective re-retrieval of English claims."""
    def __init__(self, encoder, gloss: dict):
        self.ids = list(gloss)
        self.enc = encoder
        self.emb = encoder.encode(["passage: " + gloss[i] for i in self.ids], normalize_embeddings=True,
                                  show_progress_bar=False) if self.ids else None

    def search(self, text: str, k: int = 5) -> list[str]:
        if self.emb is None:
            return []
        q = self.enc.encode(["query: " + text], normalize_embeddings=True)[0]
        return [self.ids[i] for i in (self.emb @ q).argsort()[::-1][:k]]


def _fold(t: str) -> str:
    import unicodedata
    return unicodedata.normalize("NFKD", t).encode("ascii", "ignore").decode().lower()


def _vyadhi_gate_keys(vyadhi: str):
    """Everything that marks a verse as belonging to this Vyādhi: its discovered chapters,
    the stems the knowledge graph uses for it, and name fragments. Cached per Vyādhi.

    The old gate folded the disease name to its first five letters, which fails whenever the
    texts name the condition differently from its disease label — e.g. Anidrā (a-nidrā) is
    discussed as nidrā / nidrā-nāśa, so "anidr" never matched and every correct verse was
    thrown out. The knowledge graph already knows each Vyādhi's chapters and stems, so use those.
    """
    cache = _vyadhi_gate_keys.__dict__.setdefault("_c", {})
    if vyadhi in cache:
        return cache[vyadhi]
    from . import kg
    chaps, stems, names = set(), set(), {_fold(vyadhi.split()[-1])[:5]}
    v = kg.VYADHI.get(vyadhi)
    if v:
        stems = {_fold(s).replace("-", "") for s in v["stems"] if len(_fold(s).replace("-", "")) >= 3}
        names.add(_fold(v["en"].split("(")[0].strip())[:5])
        try:  # needs the corpus; the stems and names above still gate without it
            chaps = {c for c, _ in kg.vyadhi_chapters().get(vyadhi, [])}
        except Exception:
            chaps = set()
    cache[vyadhi] = (chaps, stems, {n for n in names if len(n) >= 4})
    return cache[vyadhi]


def chapter_gate(vid: str, vyadhi: str | None, verses: dict) -> bool:
    """A witness for a claim about Vyādhi X must plausibly belong to X: it sits in a chapter the
    knowledge graph discovered for X, its chapter topic names X, or the verse text carries one of
    X's own terms. Stops generic verses from another disease attesting X's claims, without the old
    name-prefix fragility that silently rejected Anidrā, Vātarakta and similar conditions."""
    if not vyadhi:
        return True
    chaps, stems, names = _vyadhi_gate_keys(vyadhi)
    parts = [i for i in vid.split("+") if i in verses]
    if not parts:
        parts_ids = vid.split("+")
    else:
        parts_ids = [p["id"] if isinstance(p, dict) else p for p in parts]
    # 1. the verse sits in a chapter the KG found for this Vyādhi
    for pid in parts_ids:
        if ".".join(pid.split(".")[:3]) in chaps:
            return True
    # 2. the chapter heading names the condition
    topic = _fold(chapter_topic(parts_ids[0]) or "")
    if any(n and n in topic for n in names) or any(st in topic for st in stems):
        return True
    # 3. one of the Vyādhi's own terms appears in the verse text
    for pid in parts_ids:
        if pid in verses:
            txt = _fold(verses[pid]["iast"]).replace("-", "")
            if any(st in txt for st in stems) or any(n and n in txt for n in names):
                return True
    return False


def nli_claim(text: str, vyadhi: str | None) -> str:
    """The claim as the English NLI model should read it.

    Claims name the condition by its label ("Anidrā involves Vāta"), but the verses describe it
    in other words ("From loss of sleep: … diseases caused by vāta"). MiniCheck cannot link
    "Anidrā" to "loss of sleep", so it scored true claims as unsupported. For conditions with a
    known alias in the knowledge graph, spell the alias out next to the name."""
    if not vyadhi:
        return text
    from . import kg
    aka = (kg.VYADHI.get(vyadhi) or {}).get("aka")
    if not aka:
        return text
    pat = re.compile("|".join(map(re.escape, dict.fromkeys([vyadhi, _fold(vyadhi)]))), re.I)
    m = pat.search(text)
    if not m or f"({aka})" in text:
        return text
    return text[:m.end()] + f" ({aka})" + text[m.end():]


def _score(mc, document: str, text: str, vyadhi: str | None) -> float:
    """MiniCheck probability; with an alias, the better of the claim as written and spelled out."""
    p = mc.prob(document, text)
    alt = nli_claim(text, vyadhi)
    return max(p, mc.prob(document, alt)) if alt != text else p


def verify(claims: list[dict], verses: dict, gloss: dict, mc: MiniCheck, retriever=None,
           tau: float = TAU, context_ids: list[str] | None = None, gloss_index: GlossIndex | None = None,
           vyadhi: str | None = None) -> dict:
    """retriever/context_ids/gloss_index switch on the Sākṣī-only corrective steps."""
    results: list[ClaimResult] = []
    dropped = []
    for c in claims:
        if _content_words(c["text"]) < 3:
            dropped.append(c["text"])
            continue
        cited = c["cites"]
        if not cited:
            status, best, p, checked = "NO_CITATION", None, 0.0, []
        else:
            unknown = [i for i in cited if i not in verses]
            known = [i for i in cited if i in verses]
            checked, best, p = [], None, 0.0
            for vid in known:
                if not chapter_gate(vid, vyadhi, verses):
                    checked.append({"id": vid, "p": 0.0, "wrong_chapter": True})
                    continue
                mq = misquote(c.get("raw", ""), verses[vid])
                if mq:
                    checked.append({"id": vid, "p": 0.0, "misquote": mq[:80]})
                    continue
                pr = _score(mc, verse_doc(verses[vid], gloss.get(vid)), c["text"], vyadhi)
                checked.append({"id": vid, "p": round(pr, 3)})
                if pr > p:
                    best, p = vid, pr
            if unknown and not known:
                status = "INVENTED_CITATION"
            elif any(x.get("misquote") for x in checked) and p < tau:
                status = "MISQUOTED"
            elif p >= tau:
                status = "ATTESTED"
            else:
                status = "UNATTESTED"
            if unknown:
                checked += [{"id": i, "p": None, "invented": True} for i in unknown]
        bad = ("UNATTESTED", "INVENTED_CITATION", "NO_CITATION", "MISQUOTED")
        tag = lambda s, new: new if s not in ("INVENTED_CITATION", "MISQUOTED") else s + "→" + new  # noqa: E731
        # (a) corrective re-retrieval: single verses found via the English gloss index
        if status in bad and gloss_index is not None:
            seen = {x["id"] for x in checked}
            for vid in [i for i in gloss_index.search(nli_claim(c["text"], vyadhi), k=8) if i not in seen and chapter_gate(i, vyadhi, verses)][:5]:
                pr = _score(mc, verse_doc(verses[vid], gloss.get(vid)), c["text"], vyadhi)
                checked.append({"id": vid, "p": round(pr, 3), "re_retrieved": True})
                if pr >= tau and pr > p:
                    best, p, status = vid, pr, tag(status, "RECITED")
        # (a2) śloka windows: a verse often completes in the next one (e.g. AH.Ni.10.2 -> 10.3)
        if status in bad and gloss_index is not None:
            for vid in [i for i in gloss_index.search(nli_claim(c["text"], vyadhi), k=6) if chapter_gate(i, vyadhi, verses)][:3]:
                pre, num = vid.rsplit(".", 1)
                if not num.isdigit():
                    continue
                win = [w for w in (f"{pre}.{int(num) - 1}", vid, f"{pre}.{int(num) + 1}") if w in gloss and verses.get(w, {}).get("source_review_status") != "pending"]
                if len(win) < 2:
                    continue
                pr = _score(mc, gloss_doc(win[0], gloss).split("] ")[0] + "] " + " ".join(gloss[w] for w in win)
                            if chapter_topic(win[0]) else " ".join(gloss[w] for w in win), c["text"], vyadhi)
                checked.append({"id": "+".join(win), "p": round(pr, 3), "window": True})
                if pr >= tau and pr > p:
                    best, p, status = vid, pr, tag(status, "JOINT")
                    break
        # (b) joint support: the claim may need several context verses together
        if status in bad and context_ids:
            ctx = [i for i in context_ids if i in verses and gloss.get(i) and chapter_gate(i, vyadhi, verses) and verses[i].get("source_review_status") != "pending"]
            if ctx:
                doc = " ".join(f"[{i}] {gloss_doc(i, gloss)}" for i in ctx)
                pr = _score(mc, doc, c["text"], vyadhi)
                checked.append({"id": "+".join(ctx), "p": round(pr, 3), "joint": True})
                if pr >= tau:
                    singles = [x for x in checked if x.get("id") in ctx and x.get("p") is not None]
                    best = max(singles, key=lambda x: x["p"])["id"] if singles else ctx[0]
                    p, status = pr, tag(status, "JOINT")
        source_review = "pending" if best and verses.get(best, {}).get("source_review_status") == "pending" else None
        if source_review and (status == "ATTESTED" or status.endswith(("RECITED", "JOINT"))):
            status = "SOURCE_REVIEW_REQUIRED"
        results.append(ClaimResult(c["text"], cited, status, best, round(p, 3), checked,
                                   c.get("parent"), c.get("parent_text"), c.get("role"), source_review))
    n = len(results)
    ok = sum(r.status == "ATTESTED" or r.status.endswith(("RECITED", "JOINT")) for r in results)
    rate = ok / n if n else 0.0
    return {
        "claims": [asdict(r) for r in results],
        "n_claims": n,
        "attested": ok,
        "attested_rate": round(rate, 3),
        "source_review_required": sum(r.status == "SOURCE_REVIEW_REQUIRED" for r in results),
        "invented_citations": sum("INVENTED" in r.status for r in results),
        "misquotes": sum("MISQUOTED" in r.status for r in results),
        "no_citation": sum(r.status.startswith("NO_CITATION") for r in results),
        "dropped_fragments": dropped,
        "withheld": rate < SECTION_MIN,
        "tau": tau,
    }
