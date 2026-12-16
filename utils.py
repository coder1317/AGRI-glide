"""Shared utilities: reproducibility, image quality, sanitization."""
import os, random, numpy as np, torch, cv2

def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False

def image_quality(img_rgb):
    """Return (ok, reasons) for an RGB image."""
    reasons=[]
    h,w=img_rgb.shape[:2]
    if h<32 or w<32: reasons.append("too_small")
    gray=cv2.cvtColor(img_rgb,cv2.COLOR_RGB2GRAY)
    brightness=float(gray.mean())
    if brightness<20: reasons.append("too_dark")
    if brightness>245: reasons.append("too_bright")
    lap_var=float(cv2.Laplacian(gray,cv2.CV_64F).var())
    if lap_var<50: reasons.append("blurry")
    return (len(reasons)==0, reasons)

def green_fraction(img_rgb):
    hsv=cv2.cvtColor(img_rgb,cv2.COLOR_RGB2HSV)
    mask=cv2.inRange(hsv,(25,30,30),(95,255,255))
    return float(np.sum(mask>0)/mask.size)