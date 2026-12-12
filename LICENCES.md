# Licence ledger

Code in this repository: **Apache-2.0**. Nothing below is committed to the repo;
every model and text is fetched at build time by `scripts/fetch_assets.sh`.

| Asset | Source | Licence | Bundled? | Notes |
|---|---|---|---|---|
| AyurParam 2.9B (GGUF Q4_K_M) | huggingface.co/arunmcops/AyurParam-GGUF | Apache-2.0 (per card) | No | Community quantisation of bharatgenai/AyurParam. Official repo is gated (Apache-2.0); BharatGen licence confirmation still requested per proposal. |
| MiniCheck-Flan-T5-Large | huggingface.co/lytang/MiniCheck-Flan-T5-Large | MIT | No | Claim verifier |
| multilingual-e5-small | huggingface.co/intfloat/multilingual-e5-small | MIT | No | Dense retrieval |
| bge-reranker-base | huggingface.co/BAAI/bge-reranker-base | MIT | No | Cross-encoder rerank |
| Aṣṭāṅgahṛdaya (Das & Emmerick transcription) | GRETIL | **CC BY-NC-SA 4.0** | No | ⚠ Non-commercial. Conflicts with the paid SaaS tiers in the business model; needs a commercial-use permission or a different edition before any paid deployment. |
| Carakasaṃhitā, selected parts (Hellwig) | GRETIL | **CC BY-NC-SA 4.0** | No | Only selected chapters exist on GRETIL. The proposal's "public-domain 1897 Caraka" edition is not yet ingested. |
| Bhāvaprakāśa, 3 vargas (Hellwig) | GRETIL | **CC BY-NC-SA 4.0** | No | Herb vargas only |
| English glosses (111 verses) | `data/corpus/gloss_core.py` | Apache-2.0 | Yes | Drafts written by Claude (AI); `reviewer: null` until BAMS leads correct them |
| Rejected: NLLB-200-distilled-600M | facebook | CC-BY-NC-4.0 | No | Tried for glossing; output unusable on classical Sanskrit |
| Planned: IndicTrans2 | ai4bharat | MIT | No | Gated on HF; needs a token |
| NAMASTE codes | namaste.ayush.gov.in | Govt. of India terms | No | Not fetched; `data/codes.yaml` is empty until filled from the portal |
| ICD-11 TM2 codes | WHO ICD-API | WHO terms (CC BY-ND 3.0 IGO) | No | Needs API client credentials |
| Schedule E(1) list | Drugs & Cosmetics Rules; G.S.R. 862(E) (2026) | Government notification | Rules YAML | Current YAML is the commonly cited pre-2026 list; must be replaced with the G.S.R. 862(E) text |

**Patient data:** the demo uses only synthetic vignettes (`data/demo_cases.json`).
Cases are held in memory and never written to disk. Real deployments need consent
capture, de-identification and encryption at rest before any patient data enters.

## Supplied Amlapitta reference

`data/references/amlapitta_madhava_nidana_51.pdf` is a user-supplied secondary compilation. Source edition, reviewer and redistribution rights are not established. The PDF is kept local and excluded from GitHub. Six diagnostic source sections are indexed with `source_review_status=pending`; they cannot independently establish attestation. The modern management sections and treatment doses are excluded. Provenance and SHA-256 are recorded in `data/references/amlapitta_madhava_51_provenance.json`.

The user-supplied AYUDOC battery PDF, Ayurvedic dictionary PDF, and voice/photo proposal DOCX are also kept local because redistribution rights are not established. Their provenance records remain in the repository.
