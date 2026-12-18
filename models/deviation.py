"""Deviation engine: 26 leaf params + 78-dim vector + health score + signature."""
import cv2, json, numpy as np
from pathlib import Path
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

PARAM_NAMES = ["Mean Hue","Hue Std","Mean Saturation","Mean Value","Hue Peak","Saturation Drop",
 "Lightness L*","Green-Red a*","Blue-Yellow b*","a* Deviation","b* Deviation",
 "Excess Green ExG","ExG Deviation","NDI","Red-Green Ratio","Disease CDI",
 "GLCM Contrast","GLCM Correlation","GLCM Energy","GLCM Homogeneity","GLCM Entropy",
 "LBP Uniform Ratio","LBP Entropy","Lesion Coverage","Lesion Count","Mean Lesion Size"]
KEY_INDICES = [9,10,12,15,16,17,23]

def segment_leaf(img_rgb):
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, (25,30,30), (95,255,255))
    if np.sum(mask>0) < 100:
        mask = np.ones(img_rgb.shape[:2], dtype=np.uint8)*255
    return mask

def extract_26_params(img_rgb):
    h,w = img_rgb.shape[:2]; tot_px = h*w
    mask = segment_leaf(img_rgb); leaf_px = max(int(np.sum(mask>0)),1)
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    Hm = hsv[:,:,0][mask>0]; Sm = hsv[:,:,1][mask>0]; Vm = hsv[:,:,2][mask>0]
    F00 = float(np.mean(Hm)/180.0); F01 = float(np.std(Hm)/90.0)
    F02 = float(np.mean(Sm)/255.0); F03 = float(np.mean(Vm)/255.0)
    hist,_ = np.histogram(Hm, bins=18, range=(0,180)); F04 = float(np.argmax(hist)/18.0)
    F05 = float(np.sum(Sm<50)/leaf_px)
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab[:,:,0]*=100.0/255.0; lab[:,:,1]-=128.0; lab[:,:,2]-=128.0
    Lm,Am,Bm = (lab[:,:,i][mask>0] for i in range(3))
    F06 = float(np.mean(Lm)/100.0); F07 = float((np.mean(Am)+128.0)/256.0)
    F08 = float((np.mean(Bm)+128.0)/256.0)
    R = img_rgb[:,:,0].astype(np.float32); G = img_rgb[:,:,1].astype(np.float32); B = img_rgb[:,:,2].astype(np.float32)
    ExG = 2*G - R - B
    ExGn = (ExG-ExG.min())/(ExG.max()-ExG.min()+1e-8)
    F11 = float(np.mean(ExGn[mask>0]))
    Gm = G[mask>0]; Rm = R[mask>0]
    NDI = np.mean((Gm-Rm)/(Gm+Rm+1e-8)); F13 = float((NDI+1.0)/2.0)
    F14 = float(np.mean(R[mask>0]/(G[mask>0]+1e-8)))/3.0
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    gray_q = (gray//16).astype(np.uint8)
    angles = [0, np.pi/4, np.pi/2, 3*np.pi/4]
    glcm = graycomatrix(gray_q, [1], angles, 16, symmetric=True, normed=True)
    F16 = float(np.mean(graycoprops(glcm,'contrast'))/20.0)
    F17 = float((np.mean(graycoprops(glcm,'correlation'))+1)/2.0)
    F18 = float(np.mean(graycoprops(glcm,'energy')))
    F19 = float(np.mean(graycoprops(glcm,'homogeneity')))
    g = glcm[:,:,0,0]+1e-8; F20 = float(-np.sum(g*np.log2(g))/10.0)
    lbp = local_binary_pattern(gray, P=8, R=1, method='uniform')
    lhist,_ = np.histogram(lbp, bins=10, range=(0,10), density=True)
    F21 = float(np.sum(lhist[:9])); F22 = float(-np.sum(lhist*np.log2(lhist+1e-8))/np.log2(10))
    dis_mask = ((ExGn<0.3)&(mask>0)).astype(np.uint8)*255
    F23 = float(np.sum(dis_mask>0)/leaf_px)
    n_lbl,_,stats,_ = cv2.connectedComponentsWithStats(dis_mask)
    F24 = min((n_lbl-1)/50.0,1.0)
    F25 = float(np.mean(stats[1:,cv2.CC_STAT_AREA]))/tot_px if n_lbl>1 else 0.0
    fv = np.array([F00,F01,F02,F03,F04,F05,F06,F07,F08,0.0,0.0,F11,0.0,F13,F14,0.0,
                   F16,F17,F18,F19,F20,F21,F22,F23,F24,F25], dtype=np.float32)
    return np.clip(fv,0.0,1.0)

# Comparison runs use measured features only. Reserved slots are padding, never
# interpreted as healthy references or passed to the deviation calculation.
FEATURE_VERSION = "rgb-measured-v2"


def measured_features(img_rgb):
    raw = extract_26_params(img_rgb)
    if raw.shape != (26,) or not np.isfinite(raw).all():
        raise ValueError("Invalid RGB measurements")
    return np.pad(raw, (0, 52))


def build_78_vector(raw, baseline):
    if raw.shape != (26,) or baseline.shape != (26,) or not (
        np.isfinite(raw).all() and np.isfinite(baseline).all()
    ):
        raise ValueError("Expected finite 26-element measurements and baseline")
    raw = raw.copy()
    raw[9]  = float(np.abs(raw[7]-baseline[7]))
    raw[10] = float(np.abs(raw[8]-baseline[8]))
    raw[12] = float(np.abs(baseline[11]-raw[11])/(baseline[11]+1e-8))
    raw[15] = float(0.4*raw[12]+0.4*raw[9]+0.2*raw[0])
    raw = np.clip(raw,0.0,1.0)
    deviation = np.clip(raw-baseline, -1.0, 1.0)
    return np.concatenate([raw, baseline, deviation]).astype(np.float32)

def compute_health_score(raw):
    cdi = float(raw[15]); return round((1.0-min(cdi,1.0))*100,1)

def generate_signature(raw, baseline):
    sig={}
    for idx in KEY_INDICES:
        dev = float(raw[idx]-baseline[idx])
        sig[PARAM_NAMES[idx]] = {"current":round(float(raw[idx]),4),"healthy":round(float(baseline[idx]),4),
            "deviation":round(dev,4),"pct_change":round(dev/(baseline[idx]+1e-8)*100,1),
            "status":"ELEVATED" if abs(dev)>0.10 else "NORMAL"}
    return sig

class DeviationEngine:
    def __init__(self, baseline_path):
        with open(baseline_path) as f: data=json.load(f)
        self.baselines = {k:np.array(v,dtype=np.float32) for k,v in data["baselines"].items()}
    def get_baseline(self, crop_type):
        key = (crop_type or "").strip().lower()
        if not key or key not in self.baselines:
            raise ValueError("An independently known crop with a stored baseline is required")
        return self.baselines[key]
    def features(self, img_rgb, crop_type):
        baseline = self.get_baseline(crop_type)
        return build_78_vector(extract_26_params(img_rgb), baseline)

    def process(self, img_rgb, crop_type="unknown"):
        vec78 = self.features(img_rgb, crop_type)
        baseline = vec78[26:52]
        health = compute_health_score(vec78[:26])
        sig = generate_signature(vec78[:26], baseline)
        return vec78, health, sig
    def green_fraction(self, img_rgb):
        mask = segment_leaf(img_rgb)
        return float(np.sum(mask>0)/mask.size)

KNOWN_VERSION = "rgb-known-v4"
MISSING_CROPS = {"rice", "orange", "squash"}


def derive(raw, center):
    """All inputs are normalized. Derive color departures without dividing by hue/ExG."""
    x = np.asarray(raw, dtype=np.float64).copy()
    if x.shape[-1:] != (26,) or not np.isfinite(x).all() or np.any((x < 0) | (x > 1)):
        raise ValueError("Invalid RGB measurements")
    for target, source in ((9, 7), (10, 8), (12, 11)):
        x[..., target] = np.abs(x[..., source] - center[source])
    # Equal-weight color departure, not a calibrated severity or health target.
    x[..., 15] = x[..., [9, 10, 12]].mean(axis=-1)
    return x


def fit_reference(raw):
    if len(raw) == 0:
        raise ValueError("No healthy training samples")
    x = derive(raw, np.median(raw, axis=0))
    median = np.median(x, axis=0)
    return dict(count=len(x), mean=x.mean(0).tolist(), std=x.std(0).tolist(),
                median=median.tolist(), mad=np.median(np.abs(x-median), axis=0).tolist())


class KnownCropEngine:
    """v4 feature contract. Crop is supplied by the caller, never a disease prediction."""
    names = PARAM_NAMES

    def __init__(self, references):
        self.centers = {}
        self.scales = {}
        if references["version"] != KNOWN_VERSION or references["split"] != "train":
            raise ValueError("Incompatible healthy references")
        if references["names"] != PARAM_NAMES or not references["crops"]:
            raise ValueError("Incompatible feature order or empty reference set")
        for crop, stats in references["crops"].items():
            values = np.array([stats[k] for k in ("mean","std","median","mad")], np.float64)
            key = crop.strip().lower()
            if (values.shape != (4,26) or not np.isfinite(values).all()
                    or np.any((values < 0) | (values > 1)) or stats["count"] <= 0
                    or key in MISSING_CROPS or not key or key in self.centers):
                raise ValueError(f"Invalid healthy reference for {crop}")
            self.centers[key] = values[2]
            # Scale floor is a numerical guard, not a replacement measurement.
            self.scales[key] = np.maximum(1.4826*values[3], 0.01)

    def key(self, crop):
        if not isinstance(crop, str) or not crop.strip():
            raise ValueError("Select a known crop before analysis")
        key = crop.strip().lower()
        key = {"corn":"corn_(maize)", "maize":"corn_(maize)", "cherry":"cherry_(including_sour)",
               "bell pepper":"pepper,_bell"}.get(key,key)
        if key not in self.centers:
            raise ValueError(f"No healthy training reference for {crop}")
        return key

    def vector(self, raw, crop):
        key = self.key(crop)
        median = self.centers[key]
        current = derive(raw, median)
        delta = current - median
        signed = delta / (self.scales[key] + np.abs(delta))
        return np.concatenate((current, median, signed)).astype(np.float32)

    def features(self, rgb, crop):
        return self.vector(extract_26_params(rgb), crop)


def known_labels(label_map):
    labels = [k for k in sorted(label_map, key=label_map.get)
              if k.partition("___")[0].lower() not in MISSING_CROPS]
    return {label:i for i,label in enumerate(labels)}
