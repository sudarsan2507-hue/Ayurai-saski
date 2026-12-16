"""FastAPI app: intake, Prakṛti, capture, pipeline, Vaidya review/sign, case sheet,
FHIR, ADR, Śikṣā mode, benchmark results. Serves the single-page UI from web/.
"""
from __future__ import annotations

import json
import os
import threading
import time
import uuid
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from . import capture, documentation, kg
from .prakriti import adaptive, battery, scoring

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
RESULTS = ROOT / "bench" / "results"
app = FastAPI(title="AyurAI-Sākṣī", version="0.1")
# The GitHub Pages showcase (docs/app.html) calls this server through a tunnel.
_origins = [o.strip() for o in os.environ.get(
    "SAKSI_CORS_ORIGINS", "https://sudarsan2507-hue.github.io").split(",") if o.strip()]
app.add_middleware(CORSMiddleware, allow_origins=_origins, allow_methods=["*"], allow_headers=["*"])

_engine = None
_load_error = None
_lock = threading.Lock()
CASES: dict[str, dict] = {}


def engine():
    global _engine, _load_error
    with _lock:
        if _engine is None:
            from .pipeline import Saksi
            try:
                _engine = Saksi(load_llm=os.environ.get("SAKSI_NO_LLM") != "1")
                _load_error = None
            except Exception as exc:
                _load_error = str(exc)
                raise
    return _engine


@app.on_event("startup")
def _warm():
    if os.environ.get("SAKSI_LAZY") != "1":
        threading.Thread(target=engine, daemon=True).start()


@app.get("/")
def landing():
    return FileResponse(WEB / "landing.html")


@app.get("/app")
def index():
    return FileResponse(WEB / "index.html")


@app.get("/assets/saksi-logo-original.png")
@app.get("/assets/saksi-logo.png")
def logo_asset():
    return FileResponse(WEB / "assets" / "saksi-logo-original.png", media_type="image/png")


@app.get("/api/health")
def health():
    from .vision_language import remote_status
    vision = remote_status()
    return {"engine_loaded": _engine is not None,
            "load_error": _load_error,
            "models": {"reasoning": _engine.llm is not None,
                       "retrieval": _engine.ret.enc is not None,
                       "reranker": _engine.ret.rr is not None,
                       "verifier": (_engine.mc is not None and
                                    (not hasattr(_engine.mc, "ready") or _engine.mc.ready())),
                       "vision": bool(vision.get("model_loaded"))} if _engine else {},
            "vision_service_ready": bool(vision.get("ready")),
            "load_s": getattr(_engine, "load_s", None),
            "verses": len(kg.load_verses()),
            "supplemental_sections": sum(bool(v.get("source_review_status")) for v in kg.load_verses().values()),
            "source_review_pending": sum(v.get("source_review_status") == "pending" for v in kg.load_verses().values()),
            "glossed": len(_engine.gloss) if _engine else None,
            "firewall_version": _engine.fw.version if _engine else None}


# ---------------------------------------------------------------- Prakṛti
@app.get("/api/battery")
def get_battery():
    def pack(items, scale):
        return [{"id": i, "domain": d, "q": q, "lakshana": l, "scale": scale} for i, d, q, l in items]
    return {"triage": scoring.TRIAGE_CONFOUNDERS,
            "vata": pack(battery.VATA, battery.VATA_SCALE), "pitta": pack(battery.PITTA, battery.PK_SCALE),
            "kapha": pack(battery.KAPHA, battery.PK_SCALE),
            "domains": {"vata": battery.VATA_DOMAINS, "pk": battery.PK_DOMAINS}}


class AdaptiveQuestionIn(BaseModel):
    answers: dict[str, float] = {}
    skipped: list[str] = []
    language: str = "English"


@app.post("/api/prakriti/next")
def prakriti_next(body: AdaptiveQuestionIn):
    return adaptive.next_question(body.answers, body.skipped, body.language)


class PrakritiIn(BaseModel):
    triage: dict[str, bool] = {}
    answers: dict[str, float] = {}
    recording_quality_ok: bool = True


@app.post("/api/prakriti/score")
def prakriti_score(body: PrakritiIn):
    t = scoring.triage(body.triage, body.recording_quality_ok)
    r = scoring.score(body.answers, t)
    return {"triage": asdict(t), "result": asdict(r)}


class FusionPreviewIn(BaseModel):
    subject_id: str
    age_years: int
    biological_sex: str
    q180_probs: dict[str, float]
    photo_probs: dict[str, float]
    voice_probs: dict[str, float]
    jihva_ama_index: float
    trait_duration_years: float
    confounders: dict = {}


@app.post("/api/prakriti/fusion-preview")
def prakriti_fusion_preview(body: FusionPreviewIn):
    from .prakriti.fusion import CaptureConfounders, MultimodalSensorInput, compute_multimodal_prakriti
    try:
        c = CaptureConfounders(**body.confounders)
        data = MultimodalSensorInput(body.subject_id, body.age_years, body.biological_sex,
                                     body.q180_probs, body.photo_probs, body.voice_probs,
                                     body.jihva_ama_index, body.trait_duration_years, c)
        return compute_multimodal_prakriti(data)
    except (ValueError, TypeError) as exc:
        raise HTTPException(422, str(exc)) from exc


# ---------------------------------------------------------------- capture
@app.get("/api/darsana/checklist")
def darsana_checklist():
    return capture.DARSANA_CHECKLIST


@app.post("/api/darsana/quality")
async def darsana_quality(file: UploadFile = File(...)):
    return capture.image_quality(await file.read())


@app.post("/api/darsana/analyse")
async def darsana_analyse(file: UploadFile = File(...), site: str = "tongue"):
    if site != "tongue":
        raise HTTPException(400, "Automated measurement is available only for tongue photos; use quality check and clinician checklist for other sites.")
    from . import vision
    data = await file.read()
    try:
        return vision.analyse(data, site).to_dict()
    except Exception as e:
        raise HTTPException(400, f"could not analyse image: {e}")


@app.post("/api/darsana/describe")
async def darsana_describe(file: UploadFile = File(...)):
    from starlette.concurrency import run_in_threadpool
    from .vision_language import describe, describe_remote
    try:
        fn = describe_remote if os.environ.get("SAKSI_VISION_URL") else describe
        return await run_in_threadpool(fn, await file.read())
    except Exception as exc:
        raise HTTPException(503, f"Image description unavailable: {exc}")


DEMO_SAMPLES = ROOT / "data" / "vision" / "demo"


def _sample_path(name: str) -> Path:
    name = Path(name).name
    for d in (DEMO_SAMPLES, ROOT / "data" / "vision" / "samples"):
        if (d / name).exists():
            return d / name
    raise HTTPException(404)


@app.get("/api/darsana/samples")
def darsana_samples():
    """Sample photos in display order, each with a label (from data/vision/demo/reference.json)."""
    ref = json.loads((DEMO_SAMPLES / "reference.json").read_text())
    return [{"name": n, "label": m["label"], "teaching": bool(m.get("teaching"))} for n, m in ref.items()
            if (DEMO_SAMPLES / n).exists()]


@app.get("/api/darsana/sample/{name}")
def darsana_sample(name: str):
    return FileResponse(_sample_path(name))


@app.get("/api/darsana/sample/{name}/result")
def darsana_sample_result(name: str):
    """Precomputed analysis of a sample photo (scripts/build_demo_samples.py), so samples open instantly."""
    p = DEMO_SAMPLES / "results" / (Path(name).stem + ".json")
    if p.exists():
        return json.loads(p.read_text())
    from . import vision
    return vision.analyse(_sample_path(name).read_bytes(), "tongue").to_dict()


@app.post("/api/sravana/features")
async def sravana(file: UploadFile = File(...)):
    try:
        return capture.voice_features(await file.read())
    except Exception as e:  # unreadable audio
        raise HTTPException(400, f"could not read audio: {e}")


# ---------------------------------------------------------------- pipeline
class CaseIn(BaseModel):
    case: dict
    mode: str = "saksi"
    vyadhi: str | None = None


@app.post("/api/case/run")
def run_case(body: CaseIn):
    e = engine()
    out = e.run(body.case, body.mode, body.vyadhi)
    cid = body.case.get("id") or str(uuid.uuid4())[:8]
    CASES[cid] = {"input": body.case, "result": out, "review": {}, "signature": None}
    out["case_key"] = cid
    return out


# Background jobs: a case takes minutes on a small CPU, so phones start a job and poll it.
JOBS: dict[str, dict] = {}
_run_lock = threading.Lock()


def _job_worker(jid: str, body: CaseIn):
    JOBS[jid]["state"] = "queued"
    with _run_lock:
        JOBS[jid]["state"] = "running"
        JOBS[jid]["started"] = time.time()
        try:
            JOBS[jid]["result"] = run_case(body)
            JOBS[jid]["state"] = "done"
        except Exception as ex:  # surface the reason to the client
            JOBS[jid]["state"] = "error"
            JOBS[jid]["error"] = str(ex)[:300]


@app.post("/api/case/start")
def start_case(body: CaseIn):
    jid = uuid.uuid4().hex[:10]
    JOBS[jid] = {"state": "queued", "created": time.time()}
    threading.Thread(target=_job_worker, args=(jid, body), daemon=True).start()
    return {"job": jid}


@app.get("/api/case/job/{jid}")
def job_status(jid: str):
    j = JOBS.get(jid)
    if not j:
        raise HTTPException(404, "Unknown job. The server may have restarted; run the case again.")
    ahead = sum(1 for k, v in JOBS.items() if v["state"] in ("queued", "running") and v["created"] < j["created"])
    out = {"state": j["state"], "ahead": ahead}
    if j.get("started"):
        out["elapsed_s"] = round(time.time() - j["started"])
    if j["state"] == "done":
        out["result"] = j["result"]
    if j["state"] == "error":
        out["error"] = j["error"]
    return out


@app.get("/api/demo-cases")
def demo_cases():
    return json.loads((ROOT / "data" / "demo_cases.json").read_text(encoding="utf-8"))


@app.get("/api/reference/amlapitta-madhava-51")
def amlapitta_reference():
    path = ROOT / "data" / "references" / "amlapitta_madhava_nidana_51.pdf"
    if not path.exists():
        raise HTTPException(404, "Reference PDF not installed")
    return FileResponse(path, media_type="application/pdf")


@app.get("/api/verse/{vid}")
def verse(vid: str):
    v = kg.load_verses().get(vid)
    if not v:
        raise HTTPException(404, "verse ID not in corpus")
    g = engine().gloss.get(vid) if _engine else None
    return {**v, "gloss": g, "gloss_method": v.get("gloss_method", "draft English gloss, pending BAMS review") if g else None}


class ReviewIn(BaseModel):
    decisions: dict[str, dict]  # claim index -> {action: agree|modify|defer, text?}
    diagnosis_agree: str = "agree"  # agree | modify | defer
    diagnosis_text: str | None = None


@app.post("/api/case/{cid}/review")
def review(cid: str, body: ReviewIn):
    c = CASES.get(cid) or HTTPException(404)
    if isinstance(c, HTTPException):
        raise c
    c["review"] = body.model_dump()
    return {"ok": True, "review": c["review"]}


def case_sheet(c: dict) -> dict:
    r, inp, rev = c["result"], c["input"], c.get("review") or {}
    claims = (r.get("verification") or {}).get("claims", [])
    decisions = rev.get("decisions", {})
    samprapti = []
    for i, cl in enumerate(claims):
        d = decisions.get(str(i), {})
        act = d.get("action", "pending")
        if act == "defer":
            continue
        samprapti.append({"text": d.get("text") or cl["text"], "best_id": cl["best_id"],
                          "status": cl["status"], "vaidya": act})
    vy = rev.get("diagnosis_text") or r.get("working_vyadhi")
    return {
        "patient": {k: inp.get(k) for k in ("id", "age", "sex", "pregnant")},
        "medications": inp.get("medications", []),
        "prakriti": inp.get("prakriti_result"),
        "findings": r.get("findings", []),
        "diagnosis": {"vyadhi": vy, "vaidya_agreed": rev.get("diagnosis_agree") == "agree",
                      "codes": documentation.codes_for(vy) if vy else None},
        "samprapti": samprapti,
        "safety": [x for x in (r.get("firewall_pre") or {}).get("cards", [])] + (r.get("firewall_post") or []),
        "verification_summary": {k: (r.get("verification") or {}).get(k) for k in
                                 ("n_claims", "attested", "attested_rate", "invented_citations", "withheld")},
        "status": r.get("status"),
        "signature": c.get("signature"),
        "disclaimer": r.get("disclaimer"),
    }


@app.get("/api/case/{cid}/sheet")
def sheet(cid: str):
    if cid not in CASES:
        raise HTTPException(404)
    return case_sheet(CASES[cid])


class SignIn(BaseModel):
    vaidya: str
    reg_no: str


@app.post("/api/case/{cid}/sign")
def sign(cid: str, body: SignIn):
    if cid not in CASES:
        raise HTTPException(404)
    c = CASES[cid]
    if c["result"].get("status") == "HALTED":
        raise HTTPException(400, "Halted case (red flag / scope): no Ayurvedic case sheet to sign.")
    s = case_sheet(c)
    c["signature"] = documentation.sign(s, body.vaidya, body.reg_no)
    s["signature"] = c["signature"]
    return {"sheet": s, "fhir": documentation.fhir_bundle(s)}


@app.get("/api/case/{cid}/fhir")
def fhir(cid: str):
    if cid not in CASES:
        raise HTTPException(404)
    return documentation.fhir_bundle(case_sheet(CASES[cid]))


class AdrIn(BaseModel):
    suspected: str
    reaction: str
    onset: str = ""
    outcome: str = ""


@app.post("/api/case/{cid}/adr")
def adr(cid: str, body: AdrIn):
    if cid not in CASES:
        raise HTTPException(404)
    return documentation.adr_draft(case_sheet(CASES[cid]), body.suspected, body.reaction, body.onset, body.outcome)


# ---------------------------------------------------------------- Śikṣā
class SiksaIn(BaseModel):
    vyadhi: str
    claims: list[dict]  # {role, text, verse}


@app.post("/api/siksa/check")
def siksa(body: SiksaIn):
    from .verifier import verify
    e = engine()
    claims = [{"text": c["text"], "cites": [c["verse"]] if c.get("verse") else [], "raw": c["text"]} for c in body.claims]
    v = verify(claims, e.verses, e.gloss, e.mc, retriever=None)
    hits = e.ret.for_vyadhi(body.vyadhi, list(kg.VYADHI[body.vyadhi]["rupa"][:3]), k=5)
    return {"verdict": v, "reference_verses": [asdict(h) for h in hits],
            "kg_profile": kg.VYADHI[body.vyadhi]}


@app.get("/api/vyadhi")
def vyadhi_list():
    return {k: {**v, "chapters": kg.vyadhi_chapters().get(k, [])} for k, v in kg.VYADHI.items()}


@app.get("/api/features")
def features():
    return {k: {"phrases": v[0], "term": v[1]} for k, v in kg.FEATURES.items()}


# ---------------------------------------------------------------- results
@app.get("/api/bench/v0")
def bench_v0():
    p = RESULTS / "summary_v0.json"
    return json.loads(p.read_text()) if p.exists() else JSONResponse({}, 404)


@app.get("/api/bench")
def bench():
    p = RESULTS / "summary.json"
    if not p.exists():
        return JSONResponse({"error": "benchmark not run yet"}, 404)
    return json.loads(p.read_text())


@app.get("/api/bench/runs")
def bench_runs():
    p = RESULTS / "runs.jsonl"
    if not p.exists():
        return []
    return [json.loads(l) for l in p.open()]
