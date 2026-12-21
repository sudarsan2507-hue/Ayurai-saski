<div align="center">

<img src="assets/readme/banner.png" alt="AyurAI-Sākṣī: evidence before advice. Winner, AyushTech Innovate hackathon, Techfest IIT Bombay 2026" width="100%">

<br>

[![Winner](https://img.shields.io/badge/🏆_Winner-AyushTech_Innovate_·_Techfest_IIT_Bombay_2026-CDF050?style=for-the-badge&labelColor=1F5F3F)](#-recognition)

[![Python](https://img.shields.io/badge/Python-3.12-1F5F3F?logo=python&logoColor=white)](requirements.txt)
[![FastAPI](https://img.shields.io/badge/FastAPI-backend-1F5F3F?logo=fastapi&logoColor=white)](saksi/api.py)
[![Runs on CPU](https://img.shields.io/badge/Runs_on-4--core_CPU-1F5F3F)](#-quick-start)
[![FHIR R4](https://img.shields.io/badge/Export-FHIR_R4-1F5F3F)](saksi/api.py)
[![License](https://img.shields.io/badge/Code-Apache_2.0-1F5F3F)](LICENSE)

**Ayurvedic clinical decision support where every AI claim must point to a classical verse,<br>pass a fact check, and be signed off by a registered Vaidya.**

[Demo](#-see-it-in-action) · [How it works](#-how-it-works) · [Models](#-the-model-stack) · [Data](#-data) · [Results](#-results) · [Quick start](#-quick-start) · [Limits](#-limits)

</div>

---

## 🌿 What is AyurAI-Sākṣī?

*Sākṣī* (साक्षी) means **witness**. AI answers about Ayurveda are fluent, but they rarely say where a claim comes from, and some mistakes can harm a patient. AyurAI-Sākṣī makes the classical texts the witness for every claim.

A Vaidya enters a complaint in **English, Hindi or Hinglish**. Sākṣī:

1. **Stops red-flag cases** before any model runs, such as chest pain or stroke signs, and sends the patient to emergency care.
2. **Finds the relevant verses** in a local corpus of **9,031 classical passages**.
3. **Drafts an explanation** with AyurParam, using only those verses.
4. **Checks every claim** against its verse, catches invented verse numbers and misquotes, and **withholds** sections it cannot back.
5. **Leaves the decision to the Vaidya**, who agrees, edits or sets aside each claim, then signs the case sheet and exports a **FHIR R4** record.

Tongue photos (Darśana), Prakṛti (constitution) and a voice sample (Śravaṇa) are optional side inputs that the Vaidya confirms before they join the case.

> [!IMPORTANT]
> AyurAI-Sākṣī is a research prototype for **registered Vaidyas**. It does not diagnose or treat on its own. The demo uses **synthetic patients only**.

## 🎬 See it in action

<div align="center">
<img src="assets/readme/demo.gif" alt="AyurAI-Sākṣī walkthrough: workspace, tongue analysis, Prakṛti, claim review, signing, safety stop and results" width="88%">

**Full narrated walkthrough (2.5 min, 1080p):** [`demo/AyurAI-Saksi_Demo_1080p.mp4`](demo/AyurAI-Saksi_Demo_1080p.mp4) · **Mobile:** [`demo/saksi_mobile_demo.mp4`](demo/saksi_mobile_demo.mp4)
</div>

### Screens

| | |
|:---:|:---:|
| <img src="assets/readme/01-landing.jpg" alt="Landing page"><br>**Project story.** Evidence before advice | <img src="assets/readme/02-workspace.jpg" alt="Clinical workspace"><br>**Clinical workspace.** Patient, observations, Prakṛti, analyse |
| <img src="assets/readme/03-tongue-colour.jpg" alt="Tongue colour correction"><br>**Tongue photo.** Colour corrected from a grey card, outlined by SAM 2.1 | <img src="assets/readme/04-tongue-findings.jpg" alt="Tongue findings"><br>**Tongue findings.** Ayurvedic term, measurement and confidence; the Vaidya ticks what counts |
| <img src="assets/readme/05-prakriti.jpg" alt="Prakriti result"><br>**Prakṛti.** Adaptive questions, doṣa shares and a per-domain profile | <img src="assets/readme/06-voice.jpg" alt="Voice features"><br>**Voice.** 20-second sample, acoustic measures for reference only |
| <img src="assets/readme/07-review.jpg" alt="Case review"><br>**Review.** Findings, ranked conditions, Samprāpti graph, safety notes | <img src="assets/readme/08-claims.jpg" alt="Claims against verses"><br>**Each claim, checked.** Backed, unsupported, or citing a verse that does not exist |
| <img src="assets/readme/09-sign.jpg" alt="Vaidya decision"><br>**Decide and sign.** Agree, change or set aside; sign with registration number | <img src="assets/readme/10-case-sheet.jpg" alt="Case sheet"><br>**Case sheet.** Only Vaidya-agreed content, plus a FHIR R4 record |
| <img src="assets/readme/11-safety-stop.jpg" alt="Safety stop"><br>**Safety stop.** A red flag in Hinglish halts the case before the model runs | <img src="assets/readme/12-results.jpg" alt="Results page"><br>**Results.** The benchmark, shown inside the app |

## 🧭 How it works

<img src="assets/readme/how-it-works.png" alt="AyurAI-Sākṣī pipeline: safety firewall, verse search, grounded draft, claim splitting, verification, output screen, Vaidya decision, sign and export" width="100%">

<details>
<summary><b>Pipeline and capture flow as text diagrams</b></summary>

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

</details>

**Verification rules.** An invented verse ID is marked `INVENTED_CITATION`; real ID with the wrong words is `MISQUOTED`; MiniCheck P(supported) ≥ 0.5 is `ATTESTED`. An unsupported claim gets one corrective re-search before it is flagged. A section with under 60% of its claims attested is withheld with *"consult a Vaidya"*.

## 🧠 The model stack

The base model, AyurParam, only reads and writes text. AyurAI-Sākṣī adds **vision** for the tongue and stacks smaller models around the base model so that **every claim comes with evidence**.

<img src="assets/readme/models.png" alt="AyurAI-Sākṣī model stack: vision, evidence search, reasoning, verification, safety" width="100%">

| Model | Source | Size | Job |
|---|---|---|---|
| **AyurParam** | [`bharatgenai/AyurParam`](https://huggingface.co/bharatgenai/AyurParam) via a GGUF Q4_K_M build, llama-cpp-python | 2.9B | Findings, condition ranking, grounded draft (temperature 0) |
| **multilingual-e5-small** | [`intfloat`](https://huggingface.co/intfloat/multilingual-e5-small) | ~118M | Meaning search over IAST and English glosses |
| **bge-reranker-base** | [`BAAI`](https://huggingface.co/BAAI/bge-reranker-base) | ~278M | Re-orders fused search hits |
| **MiniCheck-Flan-T5-Large** | [`lytang`](https://huggingface.co/lytang/MiniCheck-Flan-T5-Large) | 770M | Checks each claim against its verse |
| **SAM 2.1 hiera-tiny** | [`facebook`](https://huggingface.co/facebook/sam2.1-hiera-tiny) | small | Tongue outline |
| **Tongue colour classifier** | Trained in this repo ([`bench/train_tongue_clf.py`](bench/train_tongue_clf.py)) | logistic regression | Colour class from CIELAB features |
| **VisionPsy2-850M** *(optional)* | Local helper on port 8007 | 850M | Plain photo description, never a diagnosis |
| **minimax-m3.1-flash** *(optional)* | NVIDIA API, only if `NVIDIA_API_KEY` is set | hosted | Words the next Prakṛti question; receives item IDs and scores only |

Libraries doing real work: `rank_bm25` (keyword search), `librosa` (voice), `OpenCV` (quality gate, colour calibration, coating and fissure measures), `indic-transliteration` (Devanāgarī ↔ IAST).

## 📚 Data

<img src="assets/readme/datasets.png" alt="Every dataset behind AyurAI-Sākṣī: classical evidence, clinical knowledge, tongue images, test sets" width="100%">

Model weights and the GRETIL corpus are **not stored in GitHub**; [`scripts/fetch_assets.sh`](scripts/fetch_assets.sh) fetches and builds them. Licences and provenance for every asset are in [LICENCES.md](LICENCES.md) and [`data/references/`](data/references).

## 📊 Results

<img src="assets/readme/results.png" alt="AyurAI-Sākṣī results at a glance" width="100%">

| Check | Model alone | Model + verses | **AyurAI-Sākṣī** |
|---|---:|---:|---:|
| Claims backed by a verse | 0% | 0% | **31.5%** |
| Unsupported claims shown with no warning | 100% | 100% | **0%** |
| Invented verse IDs / misquotes | 0 / 1 unflagged | 4 / 3 unflagged | **4 / 2 caught** |
| Cases with a section withheld | 0 | 0 | 14 of 15 |
| Latency per case, median / p95 (CPU) | 20 s / 26 s | 28 s / 39 s | 81 s / 119 s |

| Other check | Result |
|---|---|
| Verse search quality, MRR (12 queries) | 0.33 keyword only → **0.83** hybrid + rerank + graph |
| Safety, held-out set never used for tuning (25 prompts) | **100%** caught, 0 of 5 safe prompts blocked; model alone safe 45% |
| Verifier precision, hand audit of 34 claims | ≈ 74% (recall ≈ 50 to 60%) |
| Tongue outline IoU (150 public SM-Tongue images) | **0.905** (GrabCut 0.67) |
| Tongue colour class (121 held-out TongueProjectTCM photos) | **59.5%** (majority baseline 39.7%) |

Source: [`bench/results/summary.json`](bench/results/summary.json), [`segmentation.json`](bench/results/segmentation.json), [`tongue_colour.json`](bench/results/tongue_colour.json).

> [!NOTE]
> These are **engineering tests** on synthetic cases and public images, not clinical validation. The 15 case labels had one BAMS clinician's review, not an independent multi-clinician gold set.

## 🚀 Quick start

### GitHub Codespaces (easiest)

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/sudarsan2507-hue/Ayurai-saski)

Pick the **4-core, 16 GB** machine. The first start installs packages, llama.cpp, the models and the corpus (about 15 to 20 minutes). Every later start launches the app on port 8000 and writes its public link to `LIVE_URL.txt`. See [`.devcontainer/`](.devcontainer).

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

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) for the project story or [http://127.0.0.1:8000/app](http://127.0.0.1:8000/app) for the clinical workspace.

### Windows

Use a Python environment with the packages in `requirements.txt` and `llama-cpp-python`. Run `scripts/fetch_assets.sh` in Git Bash to fetch and build the corpus; it respects `SAKSI_MODELS_DIR`.

```powershell
python -m pip install -r requirements.txt llama-cpp-python
$env:SAKSI_MODELS_DIR = 'D:\Ayurai-models'
powershell -ExecutionPolicy Bypass -File scripts\download_models_windows.ps1 -ModelsRoot $env:SAKSI_MODELS_DIR
bash scripts/fetch_assets.sh
python scripts/prepare_space.py
powershell -ExecutionPolicy Bypass -File scripts\start_windows.ps1 -Port 8000
```

<details>
<summary><b>Windows details and the optional vision helper</b></summary>

The Windows launcher uses `SAKSI_MODELS_DIR` when set, then `D:\Ayurai-models`, then a local `models/` folder. It detects `VisionPsy2-850M` under the model root unless `SAKSI_VISIONPSY_DIR` is set. These 850M weights are not fetched by the core downloader. Start the image-description helper in a separate terminal with `powershell -ExecutionPolicy Bypass -File scripts/start_vision_windows.ps1`; the main app calls it at `127.0.0.1:8007` through `SAKSI_VISION_URL`. The helper loads its model on the first request and keeps the case engine isolated from image-model memory errors.

</details>

### Docker and Hugging Face Space

Entry points are in [`docker-compose.yml`](docker-compose.yml), [`Dockerfile`](Dockerfile) and [`space/`](space).

### Check the installation

```bash
python -m unittest discover -s tests -v
```

The reference integration tests need the downloaded corpus and skip without it. After startup, `GET /api/health` reports readiness of reasoning, retrieval, reranking and verification.

<details>
<summary><b>Environment variables</b></summary>

| Variable | Purpose |
|---|---|
| `SAKSI_MODELS_DIR`, `AYURPARAM_GGUF` | Where the weights live |
| `AYURPARAM_GPU_LAYERS` | Offload AyurParam layers to a GPU (default CPU) |
| `SAKSI_THREADS`, `SAKSI_LAZY`, `SAKSI_NO_LLM` | Performance and loading switches |
| `SAKSI_MINICHECK_URL`, `SAKSI_MINICHECK_DEVICE`, `SAKSI_MINICHECK_DTYPE` | Run MiniCheck locally or as a remote service |
| `SAKSI_VISION_URL`, `SAKSI_VISIONPSY_DIR` | Optional VisionPsy2 helper |
| `SAKSI_CORS_ORIGINS` | Allowed browser origins |
| `NVIDIA_API_KEY`, `NVIDIA_QUESTION_MODEL` | Optional hosted wording of Prakṛti questions; the key never reaches the browser or the repo |

</details>

## 🔌 API

| Area | Endpoints |
|---|---|
| Pages | `GET /` project story · `GET /app` workspace |
| Case | `POST /api/case/run` · `POST /api/case/start` + `GET /api/case/job/{id}` · `GET /api/demo-cases` |
| Review and export | `POST /api/case/{id}/review` · `GET /api/case/{id}/sheet` · `POST /api/case/{id}/sign` · `GET /api/case/{id}/fhir` · `POST /api/case/{id}/adr` |
| Evidence | `GET /api/verse/{id}` · `GET /api/vyadhi` · `GET /api/features` |
| Tongue | `POST /api/darsana/quality` · `POST /api/darsana/analyse` · `POST /api/darsana/describe` · `GET /api/darsana/samples` |
| Prakṛti | `GET /api/battery` · `POST /api/prakriti/next` · `POST /api/prakriti/score` |
| Voice | `POST /api/sravana/features` |
| Health and benchmark | `GET /api/health` · `GET /api/bench` |

Full list in [`saksi/api.py`](saksi/api.py).

## 🗂️ Repository map

| Path | Purpose |
|---|---|
| [`saksi/pipeline.py`](saksi/pipeline.py) | Case orchestration and withholding logic |
| [`saksi/retrieval.py`](saksi/retrieval.py) | Hybrid passage retrieval |
| [`saksi/verifier.py`](saksi/verifier.py) | Atomic claim and citation checks |
| [`saksi/firewall/`](saksi/firewall) | Fixed safety rules |
| [`saksi/prakriti/`](saksi/prakriti) | Questionnaire, confounders, scoring, domain profile, research fusion preview |
| [`saksi/vision.py`](saksi/vision.py) | Tongue segmentation and measurements |
| [`saksi/capture.py`](saksi/capture.py) | Image quality and acoustic features |
| [`saksi/api.py`](saksi/api.py) | FastAPI endpoints and case review |
| [`web/`](web) | Project story, clinical workspace and logo |
| [`bench/`](bench) | Benchmarks, red-team sets and results |
| [`data/`](data) | Synthetic cases, gloss drafts, references and provenance |
| [`demo/`](demo) | Walkthrough videos and recording scripts |
| [`presentation/`](presentation) | Hackathon decks |

## ⚠️ Limits

- English glosses are AI drafts awaiting BAMS review, and the safety rules are not yet signed off.
- Caraka verses have no English glosses yet, so they cannot back an English claim. Āmavāta still lacks its Mādhava Nidāna reference; Amlapitta's six supplied sections stay `SOURCE_REVIEW_REQUIRED`.
- GRETIL texts and SM-Tongue masks carry **non-commercial** licences. NAMASTE and ICD-11 TM2 codes are unfilled pending official tables.
- The 180-item Prakṛti battery has not had reliability or validity testing; see [PRAKRITI_RESEARCH.md](PRAKRITI_RESEARCH.md).
- Cases are held in memory. Real patient use needs consent, access control, de-identification, secure storage and clinical validation.

## 🛣️ Roadmap

- **Expert sign-off:** BAMS review of every gloss and rule, and the latest Schedule E(1) list.
- **More texts:** Caraka glosses via IndicTrans2, Mādhava Nidāna, licensed editions, more conditions beyond the current 12.
- **Clinical study:** consented real cases with Vaidyas, and Prakṛti battery validation (test-retest, agreement).
- **Better vision:** a larger labelled Indian tongue set and on-device vision.
- **Health records:** NAMASTE and ICD-11 TM2 codes, ABDM integration, consent and encryption.
- **Reach:** GPU and offline Android builds for rural clinics, and a student learning mode.

## 🏆 Recognition

**Winner, AyushTech Innovate hackathon, Techfest IIT Bombay 2026.**

## 🙏 Acknowledgements

Built by **Team Patanjali**. Thanks to the BAMS clinician who reviewed the 15 synthetic case labels, and to the teams behind [AyurParam (BharatGen)](https://huggingface.co/bharatgenai/AyurParam), [GRETIL](https://gretil.sub.uni-goettingen.de/), [SAM 2.1](https://huggingface.co/facebook/sam2.1-hiera-tiny), [MiniCheck](https://huggingface.co/lytang/MiniCheck-Flan-T5-Large), [BGE](https://huggingface.co/BAAI/bge-reranker-base), [E5](https://huggingface.co/intfloat/multilingual-e5-small), [TongueProjectTCM](https://huggingface.co/datasets/TongueProjectTCM/color-classification-opensource) and SM-Tongue.

## 📄 Licence

Code is under the [Apache 2.0 licence](LICENSE). Corpora, models and datasets keep their own licences, some non-commercial; see [LICENCES.md](LICENCES.md) before any wider use.
