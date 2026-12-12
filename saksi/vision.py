"""Darśana vision pipeline — observations only, never a Doṣa verdict.

  1. quality gate       blur / exposure / colour cast (capture.image_quality)
  2. colour calibration white/grey reference card if present, else grey-world on the
                        background; reports which method was used
  3. segmentation       SAM 2.1-tiny with a centre point prompt; dark-background crops
                        use a threshold mask; GrabCut fallback
  4. measurement        CIELAB body colour, coating coverage + tint, cracks (black-hat
                        ridges), dark pigmented patches, lateral scalloping (tooth marks)
  5. colour class       logistic regression on Lab statistics, trained/evaluated on the
                        MIT TongueProjectTCM expert-labelled set
  6. observation terms  English + Ayurvedic term, confidence, measured evidence, and the
                        overlay region — for the Vaidya to confirm
"""
from __future__ import annotations

import base64
import io
import json
import os
import pickle
from dataclasses import dataclass, field, asdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
MODELS = Path(os.environ.get("SAKSI_MODELS_DIR", ROOT / "models"))
SAM_DIR = MODELS / "sam2.1-hiera-tiny"
CLF_PATH = ROOT / "data" / "vision" / "tongue_colour_clf.pkl"

# palette for overlays (BGR)
C_OUTLINE = (74, 106, 45)     # neem green
C_COAT = (31, 121, 183)       # turmeric
C_CRACK = (43, 54, 179)       # kumkum red
C_PIG = (120, 60, 90)
C_SCALLOP = (180, 120, 40)


@dataclass
class Observation:
    key: str
    english: str
    term: str
    value: str
    confidence: float
    evidence: str
    related_verse: str | None = None


@dataclass
class VisionResult:
    site: str
    quality: dict
    calibration: dict
    segmentation: dict
    measures: dict
    observations: list[Observation] = field(default_factory=list)
    colour_class: dict | None = None
    overlay_png_b64: str | None = None
    notes: list[str] = field(default_factory=list)

    def to_dict(self):
        d = asdict(self)
        return d


# ---------------------------------------------------------------- calibration
def _find_card(img: np.ndarray) -> tuple[np.ndarray, tuple] | None:
    """Largest bright, low-saturation, roughly rectangular patch = white/grey card."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    # a card under a lighting cast is no longer neutral, so allow moderate saturation and rely on shape
    m = ((hsv[..., 1] < 110) & (hsv[..., 2] > 150)).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h, w = img.shape[:2]
    best = None
    for c in cnts:
        a = cv2.contourArea(c)
        if a < 0.01 * h * w:
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        rect = a / (bw * bh)
        if rect > 0.9 and 0.5 < bw / max(bh, 1) < 2.0 and (best is None or a > best[0]):
            best = (a, (x, y, bw, bh))
    if not best:
        return None
    x, y, bw, bh = best[1]
    pad = int(min(bw, bh) * 0.15)
    patch = img[y + pad:y + bh - pad, x + pad:x + bw - pad]
    return patch, (x, y, bw, bh)


def calibrate(img: np.ndarray, bg_mask: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    card = _find_card(img)
    if card is not None:
        patch, box = card
        ref = patch.reshape(-1, 3).mean(0)
        target = ref.mean()
        method = "reference card (white/grey patch)"
    elif bg_mask is not None and bg_mask.sum() > 0.05 * bg_mask.size and img[bg_mask > 0].mean() > 40:
        ref = img[bg_mask > 0].reshape(-1, 3).mean(0)
        target, box = ref.mean(), None
        method = "grey-world on background (no card found — less reliable)"
    else:
        return img.copy(), {"method": "none (no card, dark background) — colour as captured", "gains": [1, 1, 1], "card_box": None}
    gains = np.clip(target / np.maximum(ref, 1), 0.6, 1.8)
    out = np.clip(img.astype(np.float32) * gains, 0, 255).astype(np.uint8)
    return out, {"method": method, "gains": [round(float(g), 3) for g in gains[::-1]],  # report as RGB
                 "card_box": [int(v) for v in box] if box else None}


# ---------------------------------------------------------------- segmentation
_sam = None


def _sam_load():
    global _sam
    if _sam is None:
        import torch
        from transformers import Sam2Model, Sam2Processor
        torch.set_num_threads(int(__import__("os").environ.get("SAKSI_THREADS", 4)))
        _sam = (Sam2Processor.from_pretrained(str(SAM_DIR)), Sam2Model.from_pretrained(str(SAM_DIR)).to("cuda" if torch.cuda.is_available() else "cpu").eval(), torch)
    return _sam


def smooth_mask(m: np.ndarray) -> np.ndarray:
    k = max(5, int(min(m.shape) * 0.015) | 1)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    m = cv2.GaussianBlur(m.astype(np.float32), (k, k), 0) > 0.5
    return m.astype(np.uint8)


def segment(img: np.ndarray, point: tuple[int, int] | None = None) -> tuple[np.ndarray, dict]:
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    border = np.concatenate([gray[:4].ravel(), gray[-4:].ravel(), gray[:, :4].ravel(), gray[:, -4:].ravel()])
    if (border < 18).mean() > 0.15 and (gray < 18).mean() > 0.03:
        m = (gray >= 18).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(m)
        if n > 1:
            m = (lab == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
        m = smooth_mask(m)
        return m, {"method": "pre-cropped image (dark background threshold)", "score": None}
    try:
        proc, model, torch = _sam_load()
        pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        # several prompts down the centre line (tongue position varies with framing);
        # each object gets 3 candidate masks, scored by SAM's IoU estimate x tongue-likeness
        pts = [point] if point else [(w // 2, int(h * f)) for f in (0.58, 0.45, 0.70, 0.35)]
        inp = proc(images=pil, input_points=[[[list(p)] for p in pts]], input_labels=[[[1] for _ in pts]],
                   return_tensors="pt")
        with torch.no_grad():
            out = model(**inp.to(model.device), multimask_output=True)
        masks = proc.post_process_masks(out.pred_masks.cpu(), inp["original_sizes"].cpu())[0]  # (objects, 3, H, W)
        scores = out.iou_scores[0].cpu()
        a_ch = lab_of(img)[..., 1]
        best = None
        # cascade: trust the primary (centre) prompt when its best mask is confident and tongue-like
        prim = []
        for j in range(masks.shape[1]):
            mk = masks[0, j].numpy().astype(np.uint8)
            cov = mk.mean()
            if 0.03 < cov < 0.85:
                red = float(a_ch[mk > 0].mean() - a_ch[mk == 0].mean())
                prim.append((float(scores[0, j]), mk, red))
        if prim:
            sc, mk, red = max(prim, key=lambda x: x[0])
            if sc >= 0.7 and red > 0:
                return smooth_mask(mk), {"method": "SAM 2.1-tiny, centre point prompt", "score": round(sc, 3),
                                         "prompt": list(pts[0]), "redness_contrast": round(red, 1)}
        for o in range(masks.shape[0]):
            for j in range(masks.shape[1]):
                mk = masks[o, j].numpy().astype(np.uint8)
                cov = mk.mean()
                if not 0.03 < cov < 0.85:
                    continue
                red = float(a_ch[mk > 0].mean() - a_ch[mk == 0].mean())  # tongue is redder than its surround
                s = float(scores[o, j]) * (1 + max(0.0, min(red, 30)) / 30)
                if best is None or s > best[0]:
                    best = (s, mk, float(scores[o, j]), pts[o], red)
        if best:
            return smooth_mask(best[1]), {"method": "SAM 2.1-tiny, multi-point prompt", "score": round(best[2], 3),
                                          "prompt": list(best[3]), "redness_contrast": round(best[4], 1)}
    except Exception as e:  # model missing or failed -> classical fallback
        err = str(e)[:120]
    else:
        err = "SAM masks rejected"
    m = np.zeros((h, w), np.uint8)
    rect = (int(w * .15), int(h * .2), int(w * .7), int(h * .75))
    bgd, fgd = np.zeros((1, 65)), np.zeros((1, 65))
    cv2.grabCut(img, m, rect, bgd, fgd, 4, cv2.GC_INIT_WITH_RECT)
    m = np.where((m == 1) | (m == 3), 1, 0).astype(np.uint8)
    return m, {"method": f"GrabCut fallback ({err})", "score": None}


# ---------------------------------------------------------------- measurement
def lab_of(img: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[..., 0] *= 100 / 255
    lab[..., 1] -= 128
    lab[..., 2] -= 128
    return lab


def lab_features(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    lab = lab_of(img)
    px = lab[mask > 0]
    if len(px) < 50:
        return np.zeros(18)
    q = np.percentile(px, [25, 50, 75], axis=0).ravel()
    chroma = np.hypot(px[:, 1], px[:, 2])
    hue = np.degrees(np.arctan2(px[:, 2], px[:, 1]))
    return np.concatenate([px.mean(0), px.std(0), q, [np.median(chroma), np.median(hue), (px[:, 0] < 35).mean()]])


def measure(img: np.ndarray, mask: np.ndarray) -> tuple[dict, dict[str, np.ndarray]]:
    lab = lab_of(img)
    m = mask > 0
    area = int(m.sum())
    L, A, B = lab[..., 0], lab[..., 1], lab[..., 2]
    chroma = np.hypot(A, B)
    # coating: pale & low-chroma (white) or yellowish & bright relative to the tongue body
    medL = np.median(L[m])
    coat = m & (((L > medL + 6) & (chroma < np.percentile(chroma[m], 35))) | ((B > A + 6) & (L > medL - 5)))
    coat = cv2.morphologyEx(coat.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0
    pig = m & (L < 30)
    pig = cv2.morphologyEx(pig.astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8)) > 0
    body = m & ~coat & ~pig
    # cracks: thin dark ridges -> black-hat on L, keep elongated components
    Lu = np.clip(L * 2.55, 0, 255).astype(np.uint8)
    k = max(9, int(min(img.shape[:2]) * 0.02) | 1)
    bh = cv2.morphologyEx(Lu, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    cr = ((bh > 30) & m & ~pig).astype(np.uint8)
    n, lbl, st, _ = cv2.connectedComponentsWithStats(cr)
    crack = np.zeros_like(cr)
    for i in range(1, n):
        w_, h_, a_ = st[i, cv2.CC_STAT_WIDTH], st[i, cv2.CC_STAT_HEIGHT], st[i, cv2.CC_STAT_AREA]
        if a_ > 80 and max(w_, h_) > 5 * max(1, a_ / max(w_, h_)):  # long and thin
            crack[lbl == i] = 1
    # tooth marks: lateral contour scalloping (only if the outline is fully inside the frame)
    h, w = mask.shape
    touches = mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any()
    scallops, defects_pts = None, []
    if not touches:
        cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = max(cnts, key=cv2.contourArea)
        hull = cv2.convexHull(c, returnPoints=False)
        d = cv2.convexityDefects(c, hull)
        x0, y0, bw, bh2 = cv2.boundingRect(c)
        if d is not None:
            for s, e, f, depth in d.reshape(-1, 4):
                px, py = c[f][0]
                rel = depth / 256 / max(bw, 1)
                lateral = px < x0 + 0.25 * bw or px > x0 + 0.75 * bw
                if 0.012 < rel < 0.06 and lateral and py > y0 + 0.2 * bh2:
                    defects_pts.append((int(px), int(py)))
        scallops = len(defects_pts)
    bodyLab = lab[body].mean(0) if body.sum() > 50 else lab[m].mean(0)
    coatLab = lab[coat].mean(0) if coat.sum() > 50 else None
    meas = {
        "area_px": area,
        "body_lab": [round(float(v), 1) for v in bodyLab],
        "coating_coverage_pct": round(100 * coat.sum() / max(area, 1), 1),
        "coating_tint": None if coatLab is None else ("yellowish" if coatLab[2] > 14 else "white"),
        "coating_lab": None if coatLab is None else [round(float(v), 1) for v in coatLab],
        "crack_density_pct": round(100 * crack.sum() / max(area, 1), 2),
        "pigmented_patch_pct": round(100 * pig.sum() / max(area, 1), 1),
        "lateral_scallops": scallops,
        "outline_complete": not touches,
    }
    return meas, {"coat": coat, "crack": crack.astype(bool), "pig": pig, "scallops": defects_pts}


def body_colour_word(lab3) -> tuple[str, str]:
    L, a, b = lab3
    if a < 14 and L > 62:
        return "pale", "Pāṇḍura / śveta varṇa"
    if a > 30 and L < 52:
        return "deep red", "Rakta / aruṇa varṇa"
    if a > 24:
        return "red", "Rakta varṇa"
    if b < 0 and a > 10:
        return "dusky / purplish", "Śyāva varṇa"
    return "pink", "Prakṛta (pink) varṇa"


# ---------------------------------------------------------------- classifier
def load_clf():
    if CLF_PATH.exists():
        return pickle.loads(CLF_PATH.read_bytes())
    return None


# ---------------------------------------------------------------- overlay
def overlay(img: np.ndarray, mask: np.ndarray, parts: dict, card_box=None) -> str:
    vis = img.copy()
    tint = vis.copy()
    tint[parts["coat"]] = (0.45 * np.array(C_COAT) + 0.55 * tint[parts["coat"]]).astype(np.uint8)
    tint[parts["pig"]] = (0.5 * np.array(C_PIG) + 0.5 * tint[parts["pig"]]).astype(np.uint8)
    vis = tint
    k = np.ones((3, 3), np.uint8)
    vis[cv2.dilate(parts["crack"].astype(np.uint8), k) > 0] = C_CRACK
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    t = max(2, int(min(img.shape[:2]) / 220))
    cv2.drawContours(vis, cnts, -1, C_OUTLINE, t)
    for (x, y) in parts["scallops"]:
        cv2.circle(vis, (x, y), t * 4, C_SCALLOP, t)
    if card_box:
        x, y, w, h = card_box
        cv2.rectangle(vis, (x, y), (x + w, y + h), (200, 200, 200), t)
    hh, ww = vis.shape[:2]
    s = 900 / max(hh, ww)
    if s < 1:
        vis = cv2.resize(vis, (int(ww * s), int(hh * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".png", vis)
    return base64.b64encode(buf.tobytes()).decode()


# ---------------------------------------------------------------- main entry
def analyse(data: bytes, site: str = "tongue", point: tuple[int, int] | None = None) -> VisionResult:
    from .capture import image_quality
    q = image_quality(data)
    pil = Image.open(io.BytesIO(data)).convert("RGB")
    pil.thumbnail((1400, 1400))
    raw = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
    mask, seg = segment(raw, point)
    cal, calinfo = calibrate(raw, (1 - mask).astype(np.uint8) if mask.mean() < 0.9 else None)
    meas, parts = measure(cal, mask)
    seg["coverage_of_frame_pct"] = round(100 * float(mask.mean()), 1)
    res = VisionResult(site, q, calinfo, seg, meas)
    obs = res.observations
    word, term = body_colour_word(meas["body_lab"])
    cal_ok = calinfo["method"].startswith("reference card")
    obs.append(Observation("body_colour", f"Body colour: {word}", term, f"L*a*b* {meas['body_lab']}",
                           0.75 if cal_ok else 0.5,
                           f"median CIELAB of uncoated tongue body; calibration: {calinfo['method']}"))
    cov = meas["coating_coverage_pct"]
    if cov >= 8:
        thick = "thick" if cov > 35 else "thin"
        obs.append(Observation("coating", f"{thick.title()} {meas['coating_tint']} coating, {cov}% of surface",
                               "Lipta jihvā (upalepa) — consider sāma state", f"{cov}%",
                               min(0.9, 0.55 + cov / 200), "pale low-chroma / yellowish pixels brighter than tongue body",
                               "AH.Ni.10.38"))
    else:
        obs.append(Observation("coating", "No significant coating", "Nirlipta jihvā", f"{cov}%", 0.6,
                               "coated area under 8% of surface"))
    if meas["crack_density_pct"] > 0.4:
        obs.append(Observation("cracks", f"Fissures present ({meas['crack_density_pct']}% of surface)",
                               "Sphuṭita jihvā", f"{meas['crack_density_pct']}%", 0.55,
                               "elongated dark ridges (morphological black-hat)"))
    if meas["pigmented_patch_pct"] > 2:
        obs.append(Observation("pigment", f"Dark pigmented patches ({meas['pigmented_patch_pct']}%)",
                               "Kṛṣṇa varṇa patches", f"{meas['pigmented_patch_pct']}%", 0.6,
                               "regions with L* < 30 inside the tongue; check for staining (food, tobacco)"))
    if meas["lateral_scallops"] is None:
        res.notes.append("Tooth-mark check skipped: tongue outline touches the frame edge. Ask for a photo with the whole tongue visible.")
    elif meas["lateral_scallops"] >= 3:
        obs.append(Observation("tooth_marks", f"Scalloped lateral edges ({meas['lateral_scallops']} indentations)",
                               "Danta-pada aṅkita jihvā", str(meas["lateral_scallops"]), 0.5,
                               "convexity defects on the lateral contour"))
    clf = load_clf()
    if clf is not None and site == "tongue":
        f = lab_features(cal, mask).reshape(1, -1)
        pr = clf["model"].predict_proba(f)[0]
        k = int(pr.argmax())
        res.colour_class = {"class": k, "label": clf["names"][k], "prob": round(float(pr[k]), 3),
                            "probs": [round(float(x), 3) for x in pr], "val_accuracy": clf["val_acc"],
                            "source": clf["source"]}
    res.overlay_png_b64 = overlay(cal, mask, parts, calinfo.get("card_box"))
    res.notes.append("Observation only. The Vaidya confirms each finding; no Doṣa is inferred from a photo.")
    if not q.get("ok"):
        res.notes.append("Image quality issues: " + "; ".join(q.get("issues", [])))
    return res
