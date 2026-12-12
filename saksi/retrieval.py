"""Hybrid śloka retrieval: BM25 (IAST, sandhi-light tokenisation) + dense
(multilingual-e5-small over IAST + English gloss) fused by reciprocal rank,
cross-encoder rerank (bge-reranker-base), then graph hops to the neighbouring
verses of the chapter the Vyādhi lives in. Context is capped at ≤1,200 AyurParam
tokens, top 3–5 verses.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import kg

ROOT = Path(__file__).resolve().parents[1]
MODELS = Path(os.environ.get("SAKSI_MODELS_DIR", ROOT / "models"))
GLOSS = ROOT / "data" / "corpus" / "gloss.jsonl"
EMB = ROOT / "data" / "corpus" / "emb.npy"
EMB_IDS = ROOT / "data" / "corpus" / "emb_ids.json"


def iast_tokens(s: str) -> list[str]:
    s = s.lower().replace("-", " ").replace("'", " ")
    toks = re.findall(r"[a-zāīūṛṝḷṃḥśṣṇñṅṭḍ]+", s)
    out = []
    for t in toks:
        out.append(t)
        if len(t) > 7:              # crude compound split: overlapping 5-char prefixes
            out.append(t[:5])
    return out


def load_gloss() -> dict[str, str]:
    g = {}
    if GLOSS.exists():
        with GLOSS.open(encoding="utf-8") as stream:
            for line in stream:
                r = json.loads(line)
                g[r["id"]] = r["en"]
    g.update({i: v["en"] for i, v in kg.load_verses().items() if v.get("en")})
    return g


@dataclass
class Hit:
    id: str
    score: float
    iast: str
    devanagari: str
    gloss: str | None
    source: str
    via: str
    source_review_status: str | None = None
    source_page: int | None = None


class Retriever:
    def __init__(self, use_dense=True, use_rerank=True):
        from rank_bm25 import BM25Okapi
        self.verses = kg.load_verses()
        self.ids = list(self.verses)
        self.gloss = load_gloss()
        self.bm25 = BM25Okapi([iast_tokens(self.verses[i]["iast"]) for i in self.ids])
        self.enc = self.emb = None
        if use_dense:
            from sentence_transformers import SentenceTransformer
            self.enc = SentenceTransformer(str(MODELS / "multilingual-e5-small"), device="cpu")
            self._load_or_build_emb()
        self.rr = None
        if use_rerank:
            from sentence_transformers import CrossEncoder
            self.rr = CrossEncoder(str(MODELS / "bge-reranker-base"), device="cpu", max_length=256)

    def doc_text(self, vid: str) -> str:
        g = self.gloss.get(vid)
        return self.verses[vid]["iast"] + (f" || {g}" if g else "")

    def _load_or_build_emb(self):
        if EMB.exists() and EMB_IDS.exists():
            cached_ids = json.loads(EMB_IDS.read_text())
            cached = np.load(EMB)
            if cached_ids == self.ids and cached.shape[0] == len(cached_ids):
                self.emb = cached
                return
            if cached_ids and self.ids[:len(cached_ids)] == cached_ids and cached.shape[0] == len(cached_ids):
                extra = self.enc.encode(["passage: " + self.doc_text(i) for i in self.ids[len(cached_ids):]], normalize_embeddings=True, show_progress_bar=False)
                self.emb = np.concatenate([cached, extra])
                np.save(EMB, self.emb)
                EMB_IDS.write_text(json.dumps(self.ids))
                return
        docs = ["passage: " + self.doc_text(i) for i in self.ids]
        self.emb = self.enc.encode(docs, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
        np.save(EMB, self.emb)
        EMB_IDS.write_text(json.dumps(self.ids))

    def search(self, query_iast: str, query_en: str = "", k: int = 5, prefer_chapters=None,
               restrict_glossed=False) -> list[Hit]:
        n = len(self.ids)
        ranks: dict[str, float] = {}
        bm = self.bm25.get_scores(iast_tokens(query_iast + " " + query_en))
        for r, idx in enumerate(np.argsort(-bm)[:60]):
            if bm[idx] > 0:
                ranks[self.ids[idx]] = ranks.get(self.ids[idx], 0) + 1 / (60 + r)
        if self.enc is not None:
            q = self.enc.encode(["query: " + (query_en or query_iast) + " " + query_iast], normalize_embeddings=True)[0]
            ds = self.emb @ q
            for r, idx in enumerate(np.argsort(-ds)[:60]):
                ranks[self.ids[idx]] = ranks.get(self.ids[idx], 0) + 1 / (60 + r)
        if prefer_chapters:  # graph hop: boost verses in the Vyādhi's own chapters
            for vid in list(ranks):
                if ".".join(vid.split(".")[:3]) in prefer_chapters:
                    ranks[vid] += 0.01
        if restrict_glossed:
            ranks = {k_: v for k_, v in ranks.items() if k_ in self.gloss}
        cand = sorted(ranks, key=ranks.get, reverse=True)[:30]
        if self.rr is not None and cand:
            q = (query_en + " " + query_iast).strip()
            s = self.rr.predict([(q, self.doc_text(c)) for c in cand], show_progress_bar=False)
            order = [cand[i] for i in np.argsort(-s)]
            scores = {cand[i]: float(s[i]) for i in range(len(cand))}
            via = "bm25+dense+rerank" + ("+graph" if prefer_chapters else "")
        else:
            order, scores, via = cand, ranks, "bm25+dense" if self.enc else "bm25"
        out = []
        for vid in order[:k]:
            r = self.verses[vid]
            out.append(Hit(vid, round(scores[vid], 4), r["iast"], r["devanagari"], self.gloss.get(vid), r["source"], via, r.get("source_review_status"), r.get("source_page")))
        return out

    def for_vyadhi(self, vyadhi: str, features: list[str], k: int = 5) -> list[Hit]:
        v = kg.VYADHI[vyadhi]
        chapters = {c for c, _ in kg.vyadhi_chapters().get(vyadhi, [])[:2]}
        q_iast = " ".join(v["stems"][:2] + [s for f in features for s in kg.FEATURES[f][2][:1]])
        q_en = f"{vyadhi} {v['en']}: " + ", ".join(kg.FEATURES[f][1] + " (" + kg.FEATURES[f][0][0] + ")" for f in features)
        return self.search(q_iast, q_en, k=k, prefer_chapters=chapters)
