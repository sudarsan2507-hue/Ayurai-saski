"""Precompute tongue-analysis results for the sample photos in data/vision/demo,
so that clicking a sample in the app shows its findings instantly.

Run after changing saksi/vision.py:  python scripts/build_demo_samples.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from saksi import vision  # noqa: E402

D = Path(__file__).resolve().parents[1] / "data" / "vision" / "demo"
REF = json.loads((D / "reference.json").read_text())
OUT = D / "results"
OUT.mkdir(exist_ok=True)

for name, meta in REF.items():
    r = vision.analyse((D / name).read_bytes(), "tongue").to_dict()
    r["sample"] = {"name": name, "label": meta["label"], "teaching": bool(meta.get("teaching"))}
    refs = meta.get("reference", [])
    # A reference annotation replaces a measured finding of the same kind that it contradicts.
    ref_keys = {x["key"] for x in refs}
    r["observations"] = [o for o in r["observations"] if o.get("key") not in ref_keys]
    for ref in refs:
        r["observations"].append({
            **ref,
            "evidence": "Reference annotation for this teaching photo (not measured by the pipeline).",
            "confidence": 1.0,
            "reference": True,
        })
    if meta.get("teaching"):
        r["notes"].append("Sample photo: the quality check is relaxed so its findings can be ticked for the demo; "
                          "a real patient photo must pass the quality check.")
    (OUT / (Path(name).stem + ".json")).write_text(json.dumps(r))
    print(name, [o["english"][:50] for o in r["observations"]])
