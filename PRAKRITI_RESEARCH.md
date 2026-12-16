# Prakṛti battery: what the evidence supports

This note backs the domain profile in the Prakṛti tab. It says what is supported by the classical texts and published research, what is our own design choice, and what is not yet validated.

## What the app does

The battery has 180 items: Vāta V01–V60 (0–2, 7 domains), Pitta P01–P60 and Kapha K01–K60 (0–4, 6 domains of 10 items). The items are in `saksi/prakriti/battery.py`.

- Each question now shows its doṣa and domain.
- The result has a **domain profile**: for each domain, the mean answer as a share of the scale maximum, plus how many items were answered. Using the mean, not the sum, puts Vāta's 0–2 scale and Pitta/Kapha's 0–4 scale on one 0–100 range. It also stops domains with more items from scoring higher. Domains with fewer than 3 answers are greyed out as unreliable.
- The classification (Ekadoṣaja, Dvandvaja, Samadoṣaja) is unchanged. It still needs at least 90 answers, 20 per doṣa and 4 domains per doṣa. The domain profile is descriptive and does not change the label.

## Supported by the sources

- **Physical and mental traits both count.** Caraka describes each doṣa-prakṛti with physical features (build, skin, hair, joints, appetite, sleep) and mental and behavioural features (memory, temperament, steadiness). Our domains cover both (Vimāna Sthāna 8/96–98, [Caraka Saṃhitā Online: Deha prakṛti](https://www.carakasamhitaonline.com/index.php/Deha_prakriti)).
- **Research questionnaires use the same groupings.** The Prasher et al. 2008 phenotyping questionnaire covered anatomy (build, frame, size and symmetry), physiology, and endurance and aptitudes ([J Transl Med 2008](https://pmc.ncbi.nlm.nih.gov/articles/PMC2562368)).
- **Screening out temporary states is standard practice.** Govindaraj et al. 2015 used Prakṛti agreed by physicians and confirmed by software, and excluded women because menstrual phases can confound assessment ([Sci Rep 2015](https://pmc.ncbi.nlm.nih.gov/articles/PMC4625161)). Our triage gate (acute illness, endocrine disorders, steroids, pregnancy and so on) makes the result provisional for the same reason.

## Not yet validated: say so in the demo

- **Most Prakṛti tools have no validation.** A 2025 critical review found 64 Prakṛti assessment tools. Only 20 had any validation, and only CCRAS-PAS and the ACPI scale met 7 of the 9 recommended criteria ([critical review, 2025](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12631390/)). **This 180-item battery has not been through reliability or validity testing.** Its domain profile is a structured record for the Vaidya, not a measured construct.
- **What validation would look like.** The Brief Prakriti Inventory used latent class analysis and item response theory on 1,857 people ([BPI](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12780516/)). Validating this battery properly would need a similar study, plus test–retest and agreement with a Vaidya's assessment.
- **The scales don't match yet.** Vāta's 0–2, 7-domain scale versus Pitta and Kapha's 0–4, 6 × 10 is an annex mismatch. The domain profile makes intensities comparable, but the domains themselves are not identical across modules.

## AYUDOC-Param, compared

[AYUDOC-Param](https://github.com/akshaykumarb48/AYUDOC-Param) is an MIT-licensed Streamlit app by Dr. Akshay Bhadani for the same challenge. It runs AyurParam through Ollama. It uses 36 bilingual items mapped to this 180-item battery, and 18 curated ślokas.

| Idea | AYUDOC-Param | Sākṣī | Evidence |
|---|---|---|---|
| Confounder screen | 5 factors; affected items are skipped and kept out of the natal score | 10-item triage; the whole result becomes provisional | Supported in principle (Govindaraj 2015) |
| Adaptive length | Stops after 12–20 items once one doṣa leads by at least 14 points | Picks the item that best separates the leading doṣas; needs ≥ 90 for a label | Neither is validated; 14 items is a design claim, not a measured accuracy |
| 40/40/20 weights (structure / physiology / mind) | Yes | No; equal weight per item | A design choice. We found no classical or empirical source |
| Chronicity filter `1 − exp(−t/24 months)` | Yes; recent traits count less toward Prakṛti | No; questions say "usual long-term pattern" | Reasonable idea; the 24-month constant is not validated |
| Vayas age prior (A.H. Sū. 1/8) | Shown alongside the result | No | The verse links life stages to doṣa phases. That describes age and state, not natal Prakṛti, so it should not shift a Prakṛti score |
| Citation lock | Strips any śloka ID that wasn't retrieved | Every claim must be supported by a retrieved verse (MiniCheck); claims that aren't are withheld | Both are grounding checks; ours checks content, not just IDs |
| Corpus | 18 hand-picked ślokas | 9,031 GRETIL verses, 124 glossed | n/a |

**Worth considering:** asking "since when?" for items scored high, as AYUDOC does, would help separate lifelong traits from recent change (Prakṛti vs Vikṛti). Any weighting from it should be labelled heuristic until it is tested.
