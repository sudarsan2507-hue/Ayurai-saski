# Sākṣī Team Guide

This guide explains how to start, use, present, and stop the Sākṣī demo for non-technical teammates.

## What Sākṣī does

Sākṣī is an evidence-aware Ayurvedic clinical decision-support prototype. A clinician enters a complaint, adds optional tongue, Prakṛti, and voice observations, and receives a draft explanation linked to classical Ayurvedic passages. Every claim is checked against its source. The clinician can agree, edit, set aside, and sign the final case sheet.

The public demo uses synthetic patients and is built for the IIT Bombay AyushTech hackathon.

## If you are new to GitHub

Think of the repository as the project’s shared folder. A **branch** is a safe copy where a change can be prepared. A **fork** is your own GitHub copy of the repository. A **commit** is a saved change with a short description. A **pull request** asks the team to review your change before it is merged into the main project.

You do not need to understand Python or machine learning to review the website, update wording, add demo notes, or report a problem.

## How a teammate forks and works on the project

1. Open the repository at [github.com/sudarsan2507-hue/Ayurai-saski](https://github.com/sudarsan2507-hue/Ayurai-saski).
2. Click **Fork** in the top-right corner. Keep the default owner as your own GitHub account.
3. Open your fork and click **Code**, then copy the HTTPS URL if you want a local copy.
4. If you only need to edit a Markdown file, open the file in GitHub and click the pencil icon. Make the change, scroll down, write a short commit message, and choose **Create a new branch and start a pull request**.
5. If you need to test the website locally, clone the fork with GitHub Desktop or use PowerShell:

```powershell
git clone https://github.com/YOUR-USERNAME/Ayurai-saski.git
Set-Location Ayurai-saski
```

6. Make one small change at a time. Use a clear commit message such as `Clarify tongue photo instructions`.
7. Push the branch and open a pull request back to `sudarsan2507-hue/Ayurai-saski` on the `collaborator-update` branch.
8. In the pull request description, write what changed, which page was tested, and include a screenshot when the change affects the interface.

Never upload model weights, API keys, patient information, or private reference files to GitHub.

## Which files teammates should edit

| Task | File or folder |
|---|---|
| Update the hackathon story page | `web/landing.html` |
| Update the clinical workspace interface | `web/index.html` |
| Update the non-technical instructions | `TEAM_GUIDE.md` |
| Update synthetic demonstration cases | `data/demo_cases.json` |
| Update the static hosting copy | `docs/` |
| Add diagrams or approved public images | `web/assets/` |
| Check model and data restrictions | `LICENCES.md` |

When changing `web/landing.html` or `web/index.html`, update the matching file in `docs/` if the static Netlify or GitHub Pages copy must change too. Do not edit model code just to change visible wording.

## How to review a change without technical knowledge

Open the changed page in a browser and check the normal user journey from top to bottom. Confirm that headings are understandable, buttons say what they do, text is readable, and links open. Try the synthetic sample patient instead of entering real patient information.

For every review, record four things in the pull request. State what you tested, what worked, what did not work, and add a screenshot or exact error message when something failed.

## A five-minute demo script

1. Open the showcase page and explain that Sākṣī connects Ayurvedic evidence with a reviewable clinical workflow.
2. Click **Open the prototype**.
3. Select a synthetic sample patient.
4. Point out the complaint, patient context, tongue photo, confounder checks, adaptive Prakṛti questions, and voice prompt.
5. Click **Analyse completed case**.
6. Show the retrieved passages beside the reasoning.
7. Show how claim statuses identify supported claims and unsupported claims.
8. Open the clinician review controls and demonstrate agree, edit, set aside, and sign-off.
9. Explain that the system can withhold an answer when evidence is insufficient.

Do not enter real names, phone numbers, addresses, medical records, or identifiable photos during the public demo.

## Complete journey

```text
Start computer → start services → open workspace → enter complaint
→ add optional observations → analyse case → retrieve passages
→ generate AyurParam draft → verify claims → show evidence or withhold
→ clinician review and sign-off → stop services
```

## Project locations

```text
Project: D:\iitbombay hackahton\IIT-b-aryuvedha
Models:  D:\Ayurai-models
GPU Python: D:\Ayurai-torch-gpu
```

Keep the D: drive connected. The model weights stay in `D:\Ayurai-models`.

## Start the local system

Open PowerShell and run:

```powershell
Set-Location 'D:\iitbombay hackahton\IIT-b-aryuvedha'
scripts\start_windows.ps1
```

Open `http://127.0.0.1:8005/app` in the browser.

| Service | Port | Purpose |
|---|---:|---|
| Main Sākṣī app | 8005 | Interface, API, safety, retrieval, reasoning, and review |
| MiniCheck | 8006 | Claim and citation verification |
| VisionPsy2 helper | 8007 | Image description and tongue vision |

If required, start MiniCheck in another PowerShell window:

```powershell
$env:SAKSI_MODELS_DIR='D:\Ayurai-models'
$env:SAKSI_THREADS='1'
$env:SAKSI_MINICHECK_DEVICE='cpu'
& 'D:\Ayurai-torch-gpu\Scripts\python.exe' -m uvicorn saksi.minicheck_service:app --host 127.0.0.1 --port 8006
```

Start the vision helper in another window:

```powershell
Set-Location 'D:\iitbombay hackahton\IIT-b-aryuvedha'
powershell -ExecutionPolicy Bypass -File scripts\start_vision_windows.ps1 -Port 8007
```

The first model request can take longer while the weights load.

## Check readiness

Open `http://127.0.0.1:8005/api/health`. A ready system reports `true` for the engine, reasoning, retrieval, reranker, verifier, and vision services. Wait until the application header says `Ready`.

## Use the clinical workspace

1. Enter a complaint in English, Hindi, or Hinglish, or choose a synthetic sample patient.
2. Add age, sex, pregnancy or breastfeeding status, and medicines.
3. Upload a tongue photo or choose a sample. Vision checks the image and extracts available measurements. The clinician confirms usable findings.
4. Mark recent illness, medicines, pregnancy, diet, or location changes. These make Prakṛti provisional.
5. Start adaptive Prakṛti questions, show the full questionnaire, or use sample answers. The reviewed battery has 180 items. NVIDIA phrases the next approved item while local code selects valid items and calculates the score.
6. Record the guided 20-second voice prompt. The system measures pitch, loudness, voiced share, jitter, shimmer proxy, and onset rate for reference.
7. Click **Analyse completed case**. The result opens in the Review tab.

Tongue, Prakṛti, and voice inputs may be skipped for a complaint-only run. The review marks skipped data as unavailable or provisional.

## What happens inside

### Safety gate

Fixed rules check urgent or unsafe situations. A red-flag case can stop before the language model writes an answer.

### Classical retrieval

The system searches about 9,031 local Ayurvedic passages using BM25, E5 embeddings, BGE embeddings, and a reranker.

### AyurParam reasoning

AyurParam 2.9B receives the complaint, patient context, and retrieved passages. It drafts a structured explanation grounded in those passages.

### Claim verification

The draft is split into individual claims. MiniCheck and citation checks compare each claim with its cited passage. Claims can be supported, unsupported, misquoted, or marked for source review. The system can warn or withhold an answer when evidence is insufficient.

### Clinician review

The clinician sees findings, source passages, reasoning, safety cards, and claim statuses. Claims can be accepted, edited, or set aside. The clinician can sign the case sheet. A small FHIR R4 export is available.

## Technology stack

| Part | Technology | Purpose |
|---|---|---|
| Interface | HTML, CSS, JavaScript | Displays the workspace and collects inputs |
| Server | Python, FastAPI, Uvicorn | Connects the interface to rules and models |
| Reasoning | AyurParam 2.9B | Drafts context-grounded Ayurvedic reasoning |
| Search | BM25, E5, BGE | Finds relevant classical passages |
| Reranking | Cross-encoder reranker | Orders passages by relevance |
| Verification | MiniCheck and citation checks | Checks claim support |
| Vision | VisionPsy2-850M and SAM2 | Describes and measures tongue images |
| Voice | Browser recording and acoustic extraction | Measures voice features for reference |
| Prakṛti questions | NVIDIA model plus local selector | Phrases approved questions |
| Safety | Fixed Python rules | Applies red flags and withholding |
| Export | FHIR R4 draft bundle | Exports structured case data |
| Sharing | Cloudflare quick tunnel | Temporarily shares the local app |
| Showcase hosting | GitHub Pages or Netlify | Hosts the presentation website |

## Websites and hosting

The showcase source is `web\landing.html`. The static hosting copy is `docs\index.html`, with the logo in `docs\assets\`. The clinical workspace source is `web\index.html`. The `docs\app.html` file is a browser interface copy. Full model analysis requires the Python backend.

The Cloudflare link works while the local services and tunnel are running. Netlify can host the `docs` folder persistently. GitHub Pages can host the `gh-pages` branch after the repository owner enables Pages.

## Stop the system

In each PowerShell window running a service, press `Ctrl + C`. Stop the main app, MiniCheck, VisionPsy2, and the Cloudflare tunnel. Closing those terminal windows also stops temporary processes. Stopping services does not delete project or model files.

## Common problems

| Problem | Check |
|---|---|
| Site does not open | Main service is running on port 8005 |
| Loading models | Wait for `/api/health` readiness |
| Verification unavailable | MiniCheck is running on port 8006 |
| Vision unavailable | VisionPsy2 is running on port 8007 |
| GitHub Pages 404 | Owner selected `gh-pages` and `/ (root)` in Pages settings |
| Cloudflare link stopped | Restart services and create a new tunnel |

## What to do when something goes wrong

First take a screenshot and copy the visible error message. Then note the page, the button you pressed, and whether the problem happens every time. Refresh once and try the synthetic sample again. If the problem continues, open a GitHub issue or add the details to the team chat.

Do not delete model folders, reinstall Python, or change environment variables while investigating. Ask the technical owner to check the service logs first.

## Hackathon explanation

“Sākṣī accepts a complaint in the patient’s own language, adds optional tongue and voice observations, retrieves relevant Ayurvedic passages, and uses AyurParam to draft an explanation. Every claim is checked against a source. Unsupported claims are flagged or withheld. The clinician reviews, edits, and signs the final case sheet.”

## Project boundaries

- The public demo uses synthetic patients.
- Sākṣī is decision support for qualified clinicians.
- Tongue measurements require clinician confirmation.
- Voice measurements are descriptive reference features.
- NVIDIA phrases approved Prakṛti questions while local scoring remains authoritative.
- Some source glosses still require BAMS review.
- Model weights and restricted reference files stay local.
