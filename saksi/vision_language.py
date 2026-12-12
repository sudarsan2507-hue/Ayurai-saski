"""Local image descriptions for clinician review, separate from measured findings."""
import io
import os
import threading
import time
from pathlib import Path

_MODEL = None
_PROCESSOR = None
_LOCK = threading.Lock()
MODEL_DIR = Path(os.environ.get("SAKSI_VISIONPSY_DIR", r"D:\Ayurai-models\VisionPsy2-850M"))
PROMPT = "Describe only what is visibly present in this image in at most three short sentences. Identify the main object and its visible colors. If there is readable English text, quote a few clear words exactly. Do not infer a diagnosis, treatment, patient history, or hidden details. Say when something is unclear."


def describe(data: bytes) -> dict:
    global _MODEL, _PROCESSOR
    import torch
    from PIL import Image, ImageOps
    from transformers import AutoModelForImageTextToText, AutoProcessor
    image = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    image.thumbnail((1024, 1024))
    with _LOCK:
        started = time.perf_counter()
        if _MODEL is None:
            torch.set_num_threads(int(os.environ.get("SAKSI_THREADS", "4")))
            _PROCESSOR = AutoProcessor.from_pretrained(str(MODEL_DIR), local_files_only=True)
            device = "cuda" if torch.cuda.is_available() else "cpu"
            dtype = torch.bfloat16 if device == "cuda" else torch.float32
            _MODEL = AutoModelForImageTextToText.from_pretrained(str(MODEL_DIR), local_files_only=True, dtype=dtype).to(device).eval()
        messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": PROMPT}]}]
        inputs = _PROCESSOR.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt", enable_thinking=False).to(_MODEL.device)
        with torch.inference_mode():
            out = _MODEL.generate(**inputs, max_new_tokens=160, do_sample=False)
        text = _PROCESSOR.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        if not text:
            raise RuntimeError("VisionPsy2 returned an empty description")
        return {"model": MODEL_DIR.name, "device": str(_MODEL.device), "description": text, "latency_s": round(time.perf_counter()-started, 2), "review_required": True}
