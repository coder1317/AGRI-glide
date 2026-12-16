"""Honest gating: reject non-leaf / low-quality / low-confidence inputs."""
import numpy as np
from config import Config
from utils import image_quality, green_fraction

def is_likely_leaf(img_rgb, engine=None):
    ok, reasons = image_quality(img_rgb)
    gf = green_fraction(img_rgb)
    leaf_ok = ok and gf >= Config.LEAF_GREEN_MIN
    return leaf_ok, gf, reasons

def apply_gate(result, conf_threshold=None, leaf_ok=True, quality_reasons=None):
    ct = conf_threshold if conf_threshold is not None else Config.CONF_THRESHOLD
    if result is None:
        return {"status":"ERROR","message":"No prediction produced."}
    if not leaf_ok:
        return {"status":"UNKNOWN","message":"Input does not look like a plant leaf. " + (",".join(quality_reasons or []))}
    conf = result.get("disease_conf", 0.0)
    if conf < ct:
        return {"status":"UNKNOWN","message": f"Low confidence ({conf:.2f} < {ct}). Input may not be a recognized plant leaf."}
    return {"status":"OK","message":"Prediction accepted."}