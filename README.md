# AyurAI–Sākṣī

**Evidence-aware Ayurvedic clinical decision support for registered Vaidyas.**
Built for the IIT Bombay AyushTech Innovate hackathon by Team Patanjali.

Sākṣī takes a patient complaint in English, Hindi, or Hinglish; retrieves relevant classical passages; drafts a structured explanation; checks each claim against its cited source; applies fixed safety rules; and leaves the decision and signature with the clinician. The demo uses **synthetic patients only**. It is not an autonomous diagnosis or a treatment system.

| Explore | |
|---|---|
| [Clinical workspace](web/index.html) | Intake, tongue observations, Prakṛti, voice features, review, and results |
| [Project story](web/landing.html) | Hackathon problem, approach, and presentation site |
| [Synthetic cases](data/demo_cases.json) | 15 vignettes with one BAMS clinician's reviewed labels |
| [Benchmark outputs](bench/results) | Engineering evaluation artifacts and limitations |
| [Licence ledger](LICENCES.md) | Model, corpus, and data-use restrictions |

## System at a glance

```mermaid
flowchart LR
    P["Patient complaint<br/>English · Hindi · Hinglish"] --> F["Fixed safety rules"]
    F -->|red flag| H["Halt and escalate"]
    F -->|continue| K["Symptom extraction<br/>and candidate ranking"]
    K --> R["Hybrid verse retrieval<br/>BM25 + E5 + BGE"]
    C[("Classical corpus<br/>9,031 local passages")] --> R
    R --> A["AyurParam 2.9B<br/>context-grounded draft"]
    A --> V["Atomic claims<br/>MiniCheck + citation checks"]
    V --> G{"Supported?"}
    G -->|yes| O["Cited draft for review"]
    G -->|no| W["Warn or withhold"]
    O --> D["Vaidya agrees, edits,<br/>or sets aside claims"]
    W --> D
    D --> S["Reviewed case sheet<br/>optional FHIR export"]
```

The model's answer is never the final clinical record. The clinician can review the retrieved passage, edit or set aside each claim, and sign the case sheet. Unsupported claims may cause Sākṣī to withhold its answer.

### Capture and Prakṛti

```mermaid
flowchart TB
    Q["Prakṛti questionnaire<br/>30 → 90 → 180 items"] --> T["Confounder and completeness gates"]
    T --> P["Provisional or insufficient result<br/>until criteria are met"]
    I["Tongue photo"] --> IQ{"Image quality"}
    IQ -->|passes| M["SAM2 outline + measurements"]
    IQ -->|fails| X["Retake or manual observation"]
    M --> CR["Clinician confirms observations"]
    X --> CR
    A["20-second voice sample"] --> AF["Acoustic features only<br/>pitch · jitter · loudness · onset rate"]
    CR --> CASE["Case context"]
    P --> CASE
    AF --> NOTE["Reference only<br/>no diagnosis or Prakṛti score"]
```

The main demo offers **tongue photos only**. Voice measurements are descriptive and do not diagnose or score Prakṛti. The separate multimodal fusion endpoint is a research preview that needs calibrated inputs the current photo and voice pipelines do not supply.

## What is in the demo

| Area | Current behavior |
|---|---|
| Patient case | Complaint, medications and safety context; retrieved passages; model draft; citation checks; option to withhold |
| Clinician review | Agree, edit, or set aside claims; diagnosis review; clinician sign-off; reviewed case sheet |
| Prakṛti | Balanced 30-question start, optional expansion to 90 or 180, skip controls, confounder flags, provisional results |
| Tongue | Image quality check, automated measurements, and manual observation checklist |
| Voice | Guided 20-second prompt and acoustic feature measurements only |
| Results | 15 synthetic cases, one BAMS clinician's reviewed labels, benchmark artifacts, and source links |

The draft FHIR R4 bundle is an export. The learner checker and adverse-reaction draft endpoint remain in the backend but are outside the main demo navigation.

## Run locally

Model weights and the GRETIL corpus are **not in GitHub**. The corpus has non-commercial licence restrictions; read [LICENCES.md](LICENCES.md) before any broader use.

### Linux or macOS

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt llama-cpp-python
bash scripts/fetch_assets.sh
python scripts/prepare_space.py
uvicorn saksi.api:app --host 127.0.0.1 --port 8000
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) for the story or [http://127.0.0.1:8000/app](http://127.0.0.1:8000/app) for the workspace.

### Windows

Use a Python environment with the packages in `requirements.txt` and `llama-cpp-python`. On the tested workstation, the checkout is on `D:` and the weights are in `D:\Ayurai-models`; another machine can use any path through `-ModelsRoot`. Run `scripts/fetch_assets.sh` in Git Bash to fetch and build the corpus; it respects `SAKSI_MODELS_DIR`.

```powershell
python -m pip install -r requirements.txt llama-cpp-python
$env:SAKSI_MODELS_DIR = 'D:\Ayurai-models'
powershell -ExecutionPolicy Bypass -File scripts\download_models_windows.ps1 -ModelsRoot $env:SAKSI_MODELS_DIR
bash scripts/fetch_assets.sh
python scripts/prepare_space.py
powershell -ExecutionPolicy Bypass -File scripts\start_windows.ps1 -Port 8000
```

The Windows launcher uses `SAKSI_MODELS_DIR` when set, then the existing `D:\Ayurai-models` directory, then a local `models/` directory. It detects `VisionPsy2-850M` under the selected model root unless `SAKSI_VISIONPSY_DIR` is set. The 850M weights are not fetched by the core model downloader. Docker and Hugging Face Space entry points are in [docker-compose.yml](docker-compose.yml) and [space/](space/).

### Check the installation

```bash
python -m unittest discover -s tests -v
```

The five reference integration tests need the downloaded corpus; without it they skip. After startup, `GET /api/health` reports readiness for reasoning, retrieval, reranking, and verification. On the tested Windows machine the core stack took about five minutes to load.

## Evidence and evaluation

The [benchmark results](bench/results) are engineering tests on synthetic cases and public image datasets. They are **not clinical validation**. The 15 demo labels received one BAMS clinician review; they are not an independent multi-clinician gold set. The 111 English verse glosses remain drafts awaiting BAMS review.

| Check | Recorded result | Boundary |
|---|---:|---|
| Claims backed by a verse, Sākṣī-Bench v0 | 26.2% | Synthetic cases; model-alone and verse-only runs were 0% |
| Unsupported claims shown without warning | 0% | Engineering benchmark, not live clinical performance |
| Retrieval mean reciprocal rank | 0.83 | Internal retrieval set; keyword baseline 0.33 |
| Tongue outline mean IoU | 0.905 | 150 public images; not Indian patient validation |
| Tongue colour class accuracy | 59.5% | Held-out public photos; baseline 39.7% |

**Latest end-to-end check (12 December 2026):** reasoning, retrieval, reranking, and verifier loaded. Synthetic case D01 retrieved five passages and produced an Āmavāta working label, but none of its 17 generated claims had a verifiable citation. Sākṣī correctly returned `WITHHELD_CONSULT_VAIDYA`. Review, case sheet, and draft FHIR export worked. SAM2 tongue measurement and the 20-second voice feature endpoint worked separately. VisionPsy2-850M described a sample image on CUDA when isolated; starting it alongside the loaded core stack reset the server connection. The combined setup still needs a memory/stability fix.

## Repository map

| Path | Purpose |
|---|---|
| [`saksi/pipeline.py`](saksi/pipeline.py) | Case orchestration and withholding logic |
| [`saksi/retrieval.py`](saksi/retrieval.py) | Hybrid passage retrieval |
| [`saksi/verifier.py`](saksi/verifier.py) | Atomic claim and citation checks |
| [`saksi/firewall/`](saksi/firewall) | Fixed safety rules |
| [`saksi/prakriti/`](saksi/prakriti) | Questionnaire, confounders, scoring, and research fusion preview |
| [`saksi/vision.py`](saksi/vision.py) | Tongue segmentation and measurements |
| [`saksi/capture.py`](saksi/capture.py) | Image quality and acoustic features |
| [`saksi/api.py`](saksi/api.py) | FastAPI endpoints and case review |
| [`web/`](web) | Project story, clinical workspace, and logo |
| [`data/references/`](data/references) | Provenance and reviewed synthetic labels |
| [`outputs/`](outputs) | Review sheets and model-check outputs |

## Limits and source handling

- Amlapitta's six supplied Madhava Nidana reference sections remain `SOURCE_REVIEW_REQUIRED`; they cannot independently attest a claim. Āmavāta still lacks its Madhava Nidana reference.
- User-supplied reference PDFs and the voice/photo proposal DOCX remain local because redistribution rights are not established. Their provenance records are committed. The dictionary's text extraction is corrupted, so it is not used as verse evidence.
- GRETIL texts and SM-Tongue masks have non-commercial licences. NAMASTE and ICD-11 TM2 codes remain unfilled pending official sources.
- The current Vāta questionnaire differs from the supplied AYUDOC 180-item instrument. No audited migration or psychometric validation has been completed.
- This prototype holds cases in memory. Real patient use would require consent, access controls, de-identification, durable secure storage, and clinical validation.

See [LICENCES.md](LICENCES.md) for the full asset ledger.
