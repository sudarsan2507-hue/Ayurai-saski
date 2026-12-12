"""Experimental multimodal Prakriti fusion preview; not a clinical score."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List
import math

DOSHAS = ("V", "P", "K")

@dataclass
class CaptureConfounders:
    acute_uri_or_hoarseness: bool = False
    makeup_or_hair_dye_recent: bool = False
    acute_skin_flare_or_sunburn: bool = False
    ambient_noise_db: float = 999.0
    gray_card_detected: bool = False
    blur_laplacian_score: float = 0.0

@dataclass
class MultimodalSensorInput:
    subject_id: str
    age_years: int
    biological_sex: str
    q180_probs: Dict[str, float]
    photo_probs: Dict[str, float]
    voice_probs: Dict[str, float]
    jihva_ama_index: float
    trait_duration_years: float
    confounders: CaptureConfounders = field(default_factory=CaptureConfounders)

def _probabilities(name: str, values: Dict[str, float]) -> None:
    if set(values) != set(DOSHAS):
        raise ValueError(f"{name} must have exactly V, P and K")
    if any(not math.isfinite(v) or not 0 <= v <= 1 for v in values.values()):
        raise ValueError(f"{name} values must be finite probabilities in [0, 1]")
    if abs(sum(values.values()) - 1) > 0.01:
        raise ValueError(f"{name} probabilities must sum to 1")

def compute_multimodal_prakriti(data: MultimodalSensorInput) -> dict:
    """Apply the user-supplied proposal to already calibrated probability inputs.

    The current tongue/voice extractors do not produce photo_probs or voice_probs.
    This function never infers those values from raw media or changes the case score.
    """
    if not data.subject_id.strip() or not 0 <= data.age_years <= 120 or data.biological_sex not in ("F", "M"):
        raise ValueError("subject_id, age_years (0-120), and biological_sex (F/M) are required")
    for name in ("q180_probs", "photo_probs", "voice_probs"):
        _probabilities(name, getattr(data, name))
    for name in ("jihva_ama_index", "trait_duration_years"):
        v = getattr(data, name)
        if not math.isfinite(v) or v < 0:
            raise ValueError(f"{name} must be finite and non-negative")
    if data.jihva_ama_index > 1:
        raise ValueError("jihva_ama_index must be in [0, 1]")
    c = data.confounders
    if not math.isfinite(c.ambient_noise_db) or not math.isfinite(c.blur_laplacian_score):
        raise ValueError("quality values must be finite")
    c_vision = 1.0 if c.gray_card_detected and c.blur_laplacian_score >= 100.0 else 0.0
    if c.makeup_or_hair_dye_recent or c.acute_skin_flare_or_sunburn:
        c_vision *= 0.35
    c_audio = 1.0 if c.ambient_noise_db <= 40.0 and not c.acute_uri_or_hoarseness else 0.0
    persistence = 1.0 - math.exp(-data.trait_duration_years / 10.0)
    w_q, w_v, w_a = 0.65, 0.25 * c_vision * persistence, 0.10 * c_audio * persistence
    total = w_q + w_v + w_a
    fused = {d: round((w_q * data.q180_probs[d] + w_v * data.photo_probs[d] + w_a * data.voice_probs[d]) / total, 4) for d in DOSHAS}
    flags: List[str] = []
    if c_vision and max(abs(data.photo_probs[d] - data.q180_probs[d]) for d in DOSHAS) >= 0.25:
        flags.append("VISION_TRAIT_MISMATCH: Clinician should review a possible state-trait difference.")
    if data.jihva_ama_index >= 0.40:
        flags.append("JIHVA_SAMA_ALERT: Clinician should review tongue coating; no treatment rule is applied.")
    if c.acute_uri_or_hoarseness:
        flags.append("VOICE_EXCLUDED: Acute respiratory/laryngeal confounder.")
    return {"module_id": "AYUDOC-MOD-MM-PP-01", "status": "EXPERIMENTAL_RESEARCH_PREVIEW",
            "subject_id": data.subject_id, "prakriti_simplex_P": fused,
            "effective_weights": {"questionnaire_180": round(w_q / total, 3), "calibrated_vision": round(w_v / total, 3), "normalized_voice": round(w_a / total, 3)},
            "quality_confidence": {"vision": c_vision, "audio": c_audio},
            "jihva_ama_index_ENG11": round(data.jihva_ama_index, 3),
            "clinician_review_flags": flags,
            "note": "Proposed fusion formula only. Inputs require independent calibration and clinical validation; this result is not used by case analysis."}
