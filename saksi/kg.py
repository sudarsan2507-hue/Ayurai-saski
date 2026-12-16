"""Knowledge graph for the 12 priority Vyādhis.

Edges here are DRAFT hypotheses (status=draft, BAMS review pending). They are not
evidence: the pipeline only shows an edge as verified once a retrieved verse
supports it (ATTESTED_BY). The chapter each Vyādhi lives in is *discovered from
the corpus* (keyword density), not hard-coded.
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VERSES = ROOT / "data" / "corpus" / "verses.jsonl"

# feature key -> (English phrases that indicate it, Ayurvedic term, IAST stems for retrieval)
FEATURES: dict[str, tuple[list[str], str, list[str]]] = {
    "joint_pain": (["joint pain", "pain in joints", "joints hurt", "aching joints", "jodo me dard", "jodon mein dard", "जोड़ों में दर्द"], "Sandhiśūla", ["sandhi", "śūla"]),
    "joint_swelling": (["joint swelling", "swollen joint", "swelling in joints", "jodo me sujan"], "Sandhiśotha", ["śotha", "śopha", "sandhi"]),
    "morning_stiffness": (["morning stiffness", "stiff in the morning", "stiff joints", "stiffness"], "Stambha / Stabdhatā", ["stambh", "stabdh"]),
    "migratory_pain": (["moving pain", "pain moves", "shifting pain", "migratory"], "Sañcārī vedanā", ["vṛścika", "saṃcār"]),
    "heaviness": (["heaviness", "heavy body", "feel heavy", "sluggish", "bhaaripan", "bhari"], "Gaurava", ["gaurav", "guru"]),
    "low_appetite": (["no appetite", "loss of appetite", "poor appetite", "not hungry", "bhookh nahi", "bhook nahi", "भूख नहीं"], "Aruci / Agnimāndya", ["aruc", "agni-sād", "agnimānd", "mandāgn"]),
    "indigestion": (["indigestion", "food not digesting", "bloating after food", "undigested"], "Avipāka / Ajīrṇa", ["a-pāk", "avipāk", "ajīrṇ", "a-jīrṇ"]),
    "fever": (["fever", "temperature", "bukhar", "bukhaar", "बुखार"], "Jvara / Santāpa", ["jvar", "saṃtāp"]),
    "chills": (["chills", "shivering", "rigors"], "Śīta / Vepathu", ["vepath", "śīt"]),
    "body_ache": (["body ache", "body pain", "aches all over", "badan dard"], "Aṅgamarda", ["aṅga-mard", "aṅgamard"]),
    "fatigue": (["fatigue", "tired", "weakness", "low energy", "exhausted", "thakan", "kamzori"], "Śrama / Daurbalya", ["śram", "daurbaly", "klam"]),
    "lethargy": (["lethargy", "lazy", "drowsy"], "Ālasya / Tandrā", ["ālasy", "tandr"]),
    "frequent_urination": (["frequent urination", "urinating often", "passing urine often", "baar baar peshab", "बार बार पेशाब"], "Prabhūta mūtratā", ["prabhūta-mūtr", "mūtr"]),
    "turbid_urine": (["cloudy urine", "turbid urine", "sweet urine", "ants on urine"], "Āvila mūtratā", ["āvil", "mūtr"]),
    "excess_thirst": (["excessive thirst", "very thirsty", "thirst", "pyaas"], "Tṛṣṇā / Pipāsā", ["tṛṣ", "pipās"]),
    "sweet_mouth": (["sweet taste in mouth", "sweetness in mouth"], "Mukha mādhurya", ["mādhury", "madhur"]),
    "burning_hands_feet": (["burning hands", "burning feet", "burning in palms", "burning soles"], "Kara-pāda dāha", ["dāh", "pāda"]),
    "numbness": (["numbness", "tingling", "pins and needles", "jhunjhuni"], "Supti / Suptatā", ["supt"]),
    "sour_belching": (["sour belching", "acid belching", "sour burps", "khatti dakar", "खट्टी डकार"], "Amlodgāra", ["amlodgār", "amla-udgār", "udgār"]),
    "heartburn": (["heartburn", "burning in chest after food", "acidity", "burning in stomach", "seene me jalan", "pet me jalan"], "Hṛt-kaṇṭha dāha", ["dāh", "hṛd"]),
    "nausea": (["nausea", "feel like vomiting", "ji machlana", "matli"], "Utkleśa / Hṛllāsa", ["utkleś", "hṛl-lās", "hṛllās"]),
    "cough": (["cough", "coughing", "khansi", "खांसी"], "Kāsa", ["kās"]),
    "sputum": (["sputum", "phlegm", "mucus", "balgam", "kaf"], "Kapha-niṣṭhīvana", ["niṣṭhīv", "kapha"]),
    "breathlessness": (["breathless", "shortness of breath", "difficulty breathing", "saans phoolna", "dama"], "Śvāsa", ["śvās"]),
    "wheeze": (["wheeze", "wheezing", "whistling chest", "ghar ghar"], "Ghurghuraka", ["ghurghur", "ghur-ghur"]),
    "worse_at_night": (["worse at night", "at night", "night time"], "Rātrau vṛddhi", ["rātr", "niś"]),
    "relief_sitting_up": (["better sitting up", "relief sitting", "cannot lie flat"], "Āsīno labhate saukhyam", ["āsīn", "upaviṣṭ"]),
    "small_joint_feet": (["big toe", "toe pain", "pain in feet joints", "small joints of feet", "ankle pain"], "Pāda-aṅguṣṭha sandhi", ["pād", "aṅguṣṭh"]),
    "redness": (["red", "redness", "reddish"], "Rāga", ["rāg", "rakt"]),
    "itching": (["itching", "itchy", "kharish", "khujli", "खुजली"], "Kaṇḍū", ["kaṇḍ"]),
    "pallor": (["pale", "pallor", "pale skin", "pale eyes", "pale nails", "anaemia", "anemia", "khoon ki kami"], "Pāṇḍutā", ["pāṇḍu"]),
    "palpitations": (["palpitation", "heart racing", "dhadkan"], "Hṛdrava", ["hṛd-drav", "hṛddrav", "hṛt"]),
    "dizziness": (["dizziness", "dizzy", "giddiness", "chakkar"], "Bhrama", ["bhram"]),
    "periorbital_swelling": (["puffy eyes", "swelling around eyes", "swollen eyelids"], "Akṣikūṭa śotha", ["akṣi-kūṭ", "akṣikūṭ"]),
    "pica": (["craving mud", "eating clay", "craving earth", "chalk craving"], "Mṛd-bhakṣaṇa", ["mṛd"]),
    "rectal_bleeding": (["bleeding from anus", "blood in stool", "rectal bleeding", "bleeding piles"], "Raktasrāva (gudaja)", ["rakt", "gud"]),
    "anal_mass": (["piles", "mass at anus", "lump at anus", "haemorrhoid", "hemorrhoid", "bawaseer", "बवासीर"], "Gudāṅkura / Arśas", ["arś", "gud"]),
    "constipation": (["constipation", "hard stool", "kabz", "कब्ज"], "Vibandha", ["vibandh", "baddha"]),
    "painful_defecation": (["pain while passing stool", "painful defecation", "pain at anus"], "Guda śūla", ["gud", "śūla"]),
    "skin_lesion": (["skin patch", "rash", "skin lesion", "patches on skin", "eruption"], "Tvak vikāra / Maṇḍala", ["maṇḍal", "tvac", "tvak"]),
    "discoloration": (["discoloration", "discolouration", "dark patches", "white patches"], "Vaivarṇya", ["vaivarṇ", "varṇ"]),
    "scaling": (["scaling", "flaking skin", "scaly"], "Rūkṣatā / Śalka", ["rūkṣ", "matsya"]),
    "oozing": (["oozing", "discharge from skin", "weeping lesion"], "Srāva / Kleda", ["srāv", "kled"]),
    "obesity": (["obese", "obesity", "overweight", "weight gain", "fat around belly", "motapa"], "Sthaulya / Medovṛddhi", ["sthūl", "sthaulya", "med"]),
    "excess_hunger": (["excessive hunger", "always hungry", "very hungry"], "Atikṣudhā", ["kṣudh", "kṣut"]),
    "excess_sweating": (["excessive sweating", "sweat a lot", "profuse sweating", "pasina"], "Atisveda", ["sved"]),
    "body_odour": (["body odour", "body odor", "foul smell"], "Daurgandhya", ["daurgandhy", "gandh"]),
    "insomnia": (["insomnia", "can't sleep", "cannot sleep", "difficulty sleeping", "sleeplessness", "neend nahi", "नींद नहीं"], "Anidrā / Nidrānāśa", ["nidr", "a-svapn", "jāgar"]),
    "night_waking": (["wake up at night", "waking at night", "broken sleep"], "Nidrābhaṅga", ["nidr"]),
    "anxiety": (["anxiety", "anxious", "worry", "restless mind", "tension", "ghabrahat"], "Cintā / Udvega", ["cint", "udveg"]),
    "tongue_coating": (["coated tongue", "white coating on tongue", "tongue coating"], "Jihvā upalepa (coated tongue)", ["upadeh", "jihvā"]),
    "pale_tongue": (["pale tongue"], "Pāṇḍura jihvā", ["pāṇḍu"]),
    "headache": (["headache", "head ache", "sar dard", "सिर दर्द"], "Śiraḥśūla", ["śiro-ruj", "śiraḥ", "śiras"]),
}

# Vyādhi -> draft profile. dosha/dushya/srotas/agni edges are hypotheses to be attested.
VYADHI: dict[str, dict] = {
    "Āmavāta": dict(stems=["āma-vāt", "āmavāt"], en="Amavata (rheumatoid-like arthritis)",
                   rupa=["joint_pain", "joint_swelling", "morning_stiffness", "heaviness", "low_appetite", "fever", "migratory_pain", "indigestion", "lethargy"],
                   dosha=["Vāta", "Kapha"], dushya=["Rasa", "Sandhi (Asthi)"], srotas=["Rasavaha", "Asthivaha"], agni="Mandāgni (Āma)"),
    "Prameha": dict(stems=["prameh", "pramehā", "meha"], en="Prameha (diabetes-spectrum urinary disorders)",
                   rupa=["frequent_urination", "turbid_urine", "excess_thirst", "sweet_mouth", "burning_hands_feet", "fatigue", "numbness", "obesity", "excess_sweating", "tongue_coating"],
                   dosha=["Kapha", "Pitta", "Vāta"], dushya=["Medas", "Māṃsa", "Kleda"], srotas=["Mūtravaha", "Medovaha"], agni="Medodhātvagnimāndya"),
    "Amlapitta": dict(stems=["amla-pitt", "amlapitt", "amlodgār"], en="Amlapitta (hyperacidity / GERD-like)",
                   rupa=["sour_belching", "heartburn", "nausea", "indigestion", "low_appetite", "headache"],
                   dosha=["Pitta", "Kapha"], dushya=["Rasa"], srotas=["Annavaha"], agni="Vidagdha / Mandāgni"),
    "Jvara": dict(stems=["jvar"], en="Jvara (fever)",
                   rupa=["fever", "chills", "body_ache", "low_appetite", "excess_thirst", "headache", "fatigue"],
                   dosha=["Vāta", "Pitta", "Kapha"], dushya=["Rasa"], srotas=["Rasavaha"], agni="Mandāgni"),
    "Kāsa": dict(stems=["kās"], en="Kasa (cough)",
                   rupa=["cough", "sputum", "breathlessness", "headache", "fever"],
                   dosha=["Vāta", "Kapha"], dushya=["Rasa"], srotas=["Prāṇavaha"], agni="—"),
    "Tamaka Śvāsa": dict(stems=["śvās", "tamak"], en="Tamaka Shvasa (bronchial-asthma-like)",
                   rupa=["breathlessness", "wheeze", "cough", "sputum", "worse_at_night", "relief_sitting_up", "anxiety"],
                   dosha=["Vāta", "Kapha"], dushya=["Rasa"], srotas=["Prāṇavaha"], agni="—"),
    "Vātarakta": dict(stems=["vāta-śoṇit", "vātaśoṇit", "vāta-rakt", "vātarakt", "vātāsr", "vāta-asr"], en="Vatarakta (gout-like)",
                   rupa=["small_joint_feet", "joint_pain", "joint_swelling", "redness", "burning_hands_feet", "itching", "worse_at_night", "numbness"],
                   dosha=["Vāta", "Pitta"], dushya=["Rakta"], srotas=["Raktavaha"], agni="—"),
    "Pāṇḍu": dict(stems=["pāṇḍu"], en="Pandu (anaemia-like)",
                   rupa=["pallor", "fatigue", "breathlessness", "palpitations", "dizziness", "periorbital_swelling", "low_appetite", "pica", "pale_tongue"],
                   dosha=["Pitta"], dushya=["Rasa", "Rakta", "Māṃsa"], srotas=["Rasavaha", "Raktavaha"], agni="Mandāgni"),
    "Arśas": dict(stems=["arś"], en="Arshas (haemorrhoids)",
                   rupa=["anal_mass", "rectal_bleeding", "constipation", "painful_defecation", "itching", "low_appetite"],
                   dosha=["Vāta", "Pitta", "Kapha"], dushya=["Tvak", "Māṃsa", "Medas"], srotas=["Purīṣavaha"], agni="Mandāgni"),
    "Kuṣṭha": dict(stems=["kuṣṭh"], en="Kushtha (chronic skin disease)",
                   rupa=["skin_lesion", "discoloration", "itching", "scaling", "oozing", "numbness", "burning_hands_feet"],
                   dosha=["Vāta", "Pitta", "Kapha"], dushya=["Tvak", "Rakta", "Māṃsa", "Ambu"], srotas=["Rasavaha", "Raktavaha"], agni="—"),
    "Sthaulya": dict(stems=["sthūl", "sthaulya", "medo-vṛddh", "medas"], en="Sthaulya (obesity)",
                   rupa=["obesity", "excess_hunger", "excess_thirst", "excess_sweating", "breathlessness", "body_odour", "lethargy", "heaviness"],
                   dosha=["Kapha", "Vāta"], dushya=["Medas"], srotas=["Medovaha"], agni="Tīkṣṇa jāṭharāgni, Medodhātvagnimāndya"),
    "Anidrā": dict(stems=["nidrā-nāś", "a-nidr", "anidr", "a-svapn", "nidr"], en="Anidra (insomnia)",
                   aka="insomnia, loss of sleep",  # the texts say nidrā-nāśa / "sleep is lost", not "anidrā"
                   rupa=["insomnia", "night_waking", "anxiety", "fatigue", "headache", "body_ache"],
                   dosha=["Vāta", "Pitta"], dushya=["Manas", "Rasa"], srotas=["Manovaha"], agni="—"),
}


def extract_features(text: str) -> dict[str, list[str]]:
    """Deterministic lexicon match: feature -> matched phrases."""
    t = " " + (text or "").lower() + " "
    out = {}
    for key, (phrases, _, _) in FEATURES.items():
        hits = [p for p in phrases if re.search(r"(?<![a-z])" + re.escape(p.lower()) + r"(?![a-z])", t)]
        if hits:
            out[key] = hits
    return out


def rank_vyadhi(features: set[str]) -> list[tuple[str, float, list[str]]]:
    """Overlap score: matched rūpa / sqrt(len(rūpa)) — favours specific matches."""
    res = []
    for name, v in VYADHI.items():
        m = [f for f in v["rupa"] if f in features]
        if m:
            res.append((name, round(len(m) / (len(v["rupa"]) ** 0.5), 3), m))
    return sorted(res, key=lambda x: -x[1])


def discriminating_feature(a: str, b: str, asked: set[str], present: set[str]) -> str | None:
    """Next Praśna question: a feature in one candidate's rūpa but not the other's."""
    fa, fb = VYADHI[a]["rupa"], VYADHI[b]["rupa"]
    for f in fa + fb:
        if f in asked or f in present:
            continue
        if (f in fa) != (f in fb):
            return f
    return None


@lru_cache(maxsize=1)
def load_verses() -> dict[str, dict]:
    out = {}
    with VERSES.open(encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            out[r["id"]] = r
    supplement = ROOT / "data" / "corpus" / "supplemental_references.jsonl"
    if supplement.exists():
        for line in supplement.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r["id"] in out:
                raise ValueError(f"Duplicate source ID: {r['id']}")
            out[r["id"]] = r
    return out


@lru_cache(maxsize=1)
def vyadhi_chapters() -> dict[str, list[tuple[str, int]]]:
    """Discover which Nidāna/Cikitsā chapters discuss each Vyādhi by stem density."""
    verses = load_verses()
    per: dict[str, Counter] = defaultdict(Counter)
    for vid, r in verses.items():
        if r["sthana"] not in ("Su", "Ni", "Ci"):
            continue
        chap = ".".join(vid.split(".")[:3])
        if r.get("topic") in VYADHI:
            per[r["topic"]][chap] += 1
        txt = r["iast"]
        for name, v in VYADHI.items():
            n = sum(len(re.findall(s, txt)) for s in v["stems"])
            if n:
                per[name][chap] += n
    return {k: c.most_common(4) for k, c in per.items()}
