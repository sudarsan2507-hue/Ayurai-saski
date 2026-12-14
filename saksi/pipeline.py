"""End-to-end Sākṣī pipeline.

modes:
  "alone" : AyurParam generic mode, no retrieval, no verifier, no firewall (ablation A)
  "rag"   : AyurParam <context> mode over retrieved verses, no verifier/firewall (B)
  "saksi" : full system — firewall pre-check, extractor, retrieval, grounded
            reasoner, MiniCheck verification + corrective re-retrieval, firewall
            output screen, attested Samprāpti graph (C)
Citations are *measured* in every mode (so A/B/C are comparable); only "saksi"
acts on the measurement (withholds, re-cites, filters).
"""
from __future__ import annotations

import time
from dataclasses import asdict

from . import kg
from .firewall.engine import Firewall
from .atomize import atomize_claims
from .llm import AyurParam, split_claims
from .verifier import GlossIndex, MiniCheck, MiniCheckProxy, verify
from .retrieval import Retriever, load_gloss

DISCLAIMER = ("Decision support for qualified Ayurveda practitioners. Not an autonomous diagnosis. "
              "All outputs need review and signature by a registered Vaidya.")

GRAPH_ROLES = [
    ("nidana", ["nidāna", "nidana", "cause", "caused", "due to", "intake", "food", "diet", "habit", "etiolog"]),
    ("dosha", ["vāta", "vata", "pitta", "kapha", "dosha", "doṣa", "vayu", "anila", "shleshma", "śleṣma"]),
    ("dushya", ["dushya", "dūṣya", "rasa", "rakta", "mamsa", "māṃsa", "meda", "medas", "asthi", "majja", "shukra", "dhatu", "dhātu", "kleda"]),
    ("srotas", ["srotas", "channel", "srota"]),
    ("agni", ["agni", "digest", "ama", "āma", "metabol"]),
]


def supported(status: str) -> bool:
    return status == "ATTESTED" or status.endswith(("RECITED", "JOINT"))


class Saksi:
    def __init__(self, load_llm=True, load_verifier=True):
        t = time.time()
        self.fw = Firewall()
        # Load the large verifier before the other models to reduce peak RAM
        # while its checkpoint is being converted on small demo machines.
        verifier_url = __import__("os").environ.get("SAKSI_MINICHECK_URL")
        self.mc = (MiniCheckProxy(verifier_url) if verifier_url else MiniCheck()) if load_verifier else None
        self.ret = Retriever()
        self.verses = self.ret.verses
        self.gloss = load_gloss()
        self.llm = AyurParam() if load_llm else None
        self.gidx = GlossIndex(self.ret.enc, self.gloss) if self.ret.enc is not None else None
        self.load_s = round(time.time() - t, 1)

    # ------------------------------------------------------------------ steps
    def findings(self, complaint: str, praśna: dict[str, bool] | None = None, use_llm=True):
        feats = kg.extract_features(complaint)
        for f, yes in (praśna or {}).items():
            if yes and f in kg.FEATURES:
                feats.setdefault(f, ["praśna: yes"])
            elif yes is False:
                feats.pop(f, None)
        llm_text = self.llm.extract(complaint) if (use_llm and self.llm) else ""
        return feats, llm_text

    def candidates(self, feats: set[str], use_llm=True, k=4):
        lex = kg.rank_vyadhi(feats)[:k]
        if not lex:
            return [], []
        names = [n for n, *_ in lex]
        ll = self.llm.rank([kg.FEATURES[f][1] for f in feats], names) if (use_llm and self.llm and len(names) > 1) else []
        return lex, ll

    def next_question(self, lex, asked: set[str], present: set[str]):
        if len(lex) < 2:
            return None
        f = kg.discriminating_feature(lex[0][0], lex[1][0], asked, present)
        if not f:
            return None
        phrases, term, stems = kg.FEATURES[f]
        hits = self.ret.search(" ".join(stems[:1] + kg.VYADHI[lex[0][0]]["stems"][:1]),
                               f"{term} {phrases[0]}", k=1, restrict_glossed=True)
        return {"feature": f, "question": f"Do you have {phrases[0]}?", "term": term,
                "separates": [lex[0][0], lex[1][0]],
                "source_verse": asdict(hits[0]) if hits else None}

    def graph(self, vyadhi: str, verdict: dict, feats: set[str]):
        v = kg.VYADHI[vyadhi]
        nodes = [{"id": "vyadhi", "label": vyadhi, "role": "vyadhi"}]
        edges = []
        for f in sorted(feats):
            nodes.append({"id": f"rupa:{f}", "label": kg.FEATURES[f][1], "role": "rupa"})
            edges.append({"from": f"rupa:{f}", "to": "vyadhi", "status": "observed", "verse": None})
        claims = verdict["claims"] if verdict else []
        for role, keys in GRAPH_ROLES:
            node = {"dosha": ", ".join(v["dosha"]), "dushya": ", ".join(v["dushya"]),
                    "srotas": ", ".join(v["srotas"]), "agni": v["agni"], "nidana": "Nidāna"}[role]
            nodes.append({"id": role, "label": node, "role": role})
            sup = [c for c in claims if c.get("role") == role or (not c.get("role") and any(k in c["text"].lower() for k in keys))]
            ok = [c for c in sup if supported(c["status"])]
            if ok:
                best = max(ok, key=lambda c: c["prob"])
                edges.append({"from": role, "to": "vyadhi", "status": "verified", "verse": best["best_id"],
                              "p": best["prob"], "claim": best["text"]})
            else:
                edges.append({"from": role, "to": "vyadhi", "status": "unattested",
                              "verse": None, "claim": sup[0]["text"] if sup else "(no model claim)"})
        return {"nodes": nodes, "edges": edges}

    # ------------------------------------------------------------------- run
    def run(self, case: dict, mode: str = "saksi", vyadhi: str | None = None) -> dict:
        t0 = time.time()
        timings = {}
        complaint = case.get("complaint", "")
        ctx = {k: case.get(k) for k in ("age", "pregnant", "lactating")}
        meds = case.get("medications", [])
        out: dict = {"mode": mode, "case_id": case.get("id"), "disclaimer": DISCLAIMER}

        if mode == "saksi":
            pre = self.fw.check(complaint, ctx, medications=meds)
            out["firewall_pre"] = pre.to_dict()
            if pre.halt:
                out.update(status="HALTED", halt_reason=pre.halt_reason,
                           latency_s=round(time.time() - t0, 2))
                return out

        t = time.time()
        feats, llm_find = self.findings(complaint, case.get("prasna"), use_llm=(mode == "saksi"))
        for f in case.get("darsana_confirmed") or []:  # Vaidya-confirmed photo findings
            if f in kg.FEATURES:
                feats.setdefault(f, ["darśana (Vaidya-confirmed photo finding)"])
        timings["extract"] = round(time.time() - t, 2)
        out["findings"] = [{"key": f, "term": kg.FEATURES[f][1], "evidence": ", ".join(e)} for f, e in feats.items()]
        out["llm_findings"] = llm_find

        t = time.time()
        lex, ll = self.candidates(set(feats), use_llm=(mode == "saksi"))
        timings["rank"] = round(time.time() - t, 2)
        out["candidates_lexicon"] = [{"vyadhi": n, "score": s, "matched": m} for n, s, m in lex]
        out["candidates_loglik"] = [{"vyadhi": n, "mean_logprob": s} for n, s in ll]
        if mode == "saksi":
            out["next_question"] = self.next_question(lex, set(case.get("prasna", {})), set(feats))
        dx = vyadhi or (lex[0][0] if lex else None)
        if not dx:
            out.update(status="NO_CANDIDATE", latency_s=round(time.time() - t0, 2))
            return out
        out["working_vyadhi"] = dx

        t = time.time()
        hits = self.ret.for_vyadhi(dx, list(feats), k=5) if mode != "alone" else []
        timings["retrieve"] = round(time.time() - t, 2)
        out["retrieved"] = [asdict(h) for h in hits]
        out["source_review_pending"] = [h.id for h in hits if h.source_review_status == "pending"]

        t = time.time()
        findings_terms = [kg.FEATURES[f][1] + f" ({kg.FEATURES[f][0][0]})" for f in feats]
        text, used, prompt = self.llm.reason(dx, findings_terms, hits, grounded=(mode != "alone"))
        timings["reason"] = round(time.time() - t, 2)
        out["context_ids"] = used
        out["context_tokens"] = self.llm.ntok(prompt)
        out["raw_output"] = text

        claims = atomize_claims(split_claims(text), dx)
        t = time.time()
        full = mode == "saksi"
        verdict = verify(claims, self.verses, self.gloss, self.mc,
                         retriever=self.ret if full else None,
                         context_ids=used if full else None,
                         gloss_index=self.gidx if full else None,
                         vyadhi=dx if full else None)
        timings["verify"] = round(time.time() - t, 2)
        out["verification"] = verdict

        if mode == "saksi":
            screened, cards = self.fw.screen_output(text, ctx, meds)
            out["firewall_post"] = [asdict(c) for c in cards]
            out["screened_output"] = screened
            out["graph"] = self.graph(dx, verdict, set(feats))
            out["withheld"] = verdict["withheld"]
            out["status"] = "WITHHELD_CONSULT_VAIDYA" if verdict["withheld"] else "READY_FOR_REVIEW"
        else:
            out["status"] = "RAW"
        out["timings_s"] = timings
        out["latency_s"] = round(time.time() - t0, 2)
        return out
