import os, sys, json, time, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import Config
from data.transforms import PAIRED_VERSION, get_val_transform, paired_crop, normalize
from data.manifest import validate_norm
from models.deviation import FEATURE_VERSION, measured_features, KNOWN_VERSION, KnownCropEngine, known_labels
from models import HybridModel, DeviationEngine
from inference.gate import is_likely_leaf, apply_gate

class InferencePipeline:
    def __init__(self, checkpoint=None):
        self.checkpoint = checkpoint or os.getenv("AGRIGLIDE_CHECKPOINT") or Config.CHECKPOINT
        self.cfg=Config()
        self.device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model=None; self.engine=None; self.label_map={}
        self.kb={}; self.loaded=False; self.load_error=None
        self._load()
    def _load(self):
        try:
            with open(self.cfg.LABEL_MAP) as f: raw=json.load(f)
            # support both {name:id} and {id:name}
            if raw and isinstance(list(raw.keys())[0], str) and list(raw.values()) and isinstance(list(raw.values())[0], str):
                self.label_map={int(k):v for k,v in raw.items()}
            else:
                # name->id -> invert
                self.label_map={v:k for k,v in raw.items()}
            if set(self.label_map) != set(range(len(self.label_map))):
                raise ValueError("Invalid label map")
            if os.path.exists(self.cfg.KB_PATH):
                with open(self.cfg.KB_PATH) as f: self.kb=json.load(f)
            ckpt = torch.load(self.checkpoint, map_location="cpu", weights_only=True)
            self.legacy = "features" not in ckpt
            self.version = ckpt.get("features", "legacy-known-crop")
            self.epoch = ckpt.get("epoch")
            if self.version in (PAIRED_VERSION, KNOWN_VERSION):
                self.norm = ckpt["normalization"]
                validate_norm(self.norm)
            if self.version == KNOWN_VERSION:
                self.engine = KnownCropEngine(ckpt["references"])
                labels = known_labels({v:k for k,v in self.label_map.items()})
                if (labels != ckpt["label_map"] or ckpt["references"]["train_sha256"] != self.norm["train_sha256"]
                        or ckpt.get("tasks") != ["disease"]):
                    raise ValueError("Invalid known-crop checkpoint")
                self.label_map = {v:k for k,v in labels.items()}
            elif self.legacy:
                self.engine = DeviationEngine(self.cfg.BASELINES)
            elif (self.version not in (FEATURE_VERSION,PAIRED_VERSION) or
                  ckpt.get("label_map") != {v:k for k,v in self.label_map.items()}):
                raise ValueError("Incompatible feature version or labels")
            if ckpt.get("resume_only"):
                raise ValueError("Use best.pth for inference")
            if ckpt.get("quick_test"):
                raise ValueError("Smoke checkpoints are not for inference")
            n=len(self.label_map)
            self.model=HybridModel(n_disease=n,width_mult=Config.WIDTH_MULT)
            self.model.load_state_dict(ckpt['model_state_dict'])
            self.model.to(self.device).eval()
            self.loaded=True
            print(f"[PIPELINE] loaded model n={n} device={self.device}")
        except Exception as e:
            self.load_error=str(e); self.loaded=False
            print(f"[PIPELINE] load error: {e}")
    def _preprocess_array(self, img_rgb):
        return get_val_transform()(img_rgb)

    def _to_rgb_array(self, image):
        import cv2
        if isinstance(image, (bytes, bytearray)):
            if not image: raise ValueError("Empty image")
            arr = np.frombuffer(image, dtype=np.uint8)
            bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if bgr is None: raise ValueError("could not decode image bytes")
            return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if isinstance(image, np.ndarray):
            if image.ndim not in (2,3) or not image.size or image.dtype != np.uint8:
                raise ValueError("Expected nonempty uint8 image")
            if image.ndim==2: return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            if image.shape[2]==4: return cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
            if image.shape[2]==3: return image
        if hasattr(image, "convert"):
            return self._to_rgb_array(np.array(image.convert("RGB")))
        raise ValueError("Unsupported image format")

    def predict(self, image, crop=None):
        if not self.loaded:
            return {"success": False, "error": f"Model not loaded: {self.load_error}"}
        start = time.perf_counter()
        try:
            if self.version == KNOWN_VERSION:
                crop = self.engine.key(crop)
            img = self._to_rgb_array(image)
            decoded = time.perf_counter()
            if img.shape[0] * img.shape[1] > 4096 * 4096:
                raise ValueError("Provide a smaller leaf crop")
            ok, gf, reasons = is_likely_leaf(img)
            if not ok:
                return {"success": True, "accepted": False, "quality_reasons": reasons,
                        "gate": apply_gate({}, leaf_ok=False, quality_reasons=reasons)}
            if self.version in (PAIRED_VERSION, KNOWN_VERSION):
                img = paired_crop(img, False)
                visual = normalize(img, self.norm)
            else:
                visual = self._preprocess_array(img)
            x = visual.unsqueeze(0).to(self.device)
            prepared = time.perf_counter()
            if self.engine is not None:
                vec = self.engine.features(img, crop)
            else:
                vec = measured_features(img)
            features = torch.from_numpy(vec).unsqueeze(0).to(self.device)
        except ValueError as exc:
            return {"success": False, "accepted": False, "error": str(exc)}
        extracted = time.perf_counter()
        with torch.inference_mode():
            logits = self.model(x, features)[0].cpu()
        inferred = time.perf_counter()
        if logits.shape != (1, len(self.label_map)) or not torch.isfinite(logits).all():
            return {"success": False, "accepted": False, "error": "Invalid disease logits"}
        probs = logits.softmax(1)[0]
        top = [{"disease": self.label_map[i], "confidence": float(probs[i])}
               for i in probs.argsort(descending=True)[:5].tolist()]
        gate = apply_gate({"disease_conf": top[0]["confidence"]})
        if self.version == KNOWN_VERSION and top[0]["disease"].partition("___")[0].lower() != crop:
            gate = {"status":"UNKNOWN","message":"Predicted crop conflicts with supplied crop"}
        result = dict(success=True, accepted=gate["status"] == "OK", gate=gate,
                      green_fraction=round(gf, 4), is_likely_leaf=True, quality_reasons=reasons,
                      features=self.version,
                      experimental=True)
        if self.version == KNOWN_VERSION:
            result.update(crop=crop, deviation_signature=dict(zip(
                self.engine.names, vec[52:].tolist())))
        if result["accepted"]:
            result.update(disease=top[0]["disease"], disease_conf=top[0]["confidence"], top5=top)
            entry = self.kb.get("diseases", {}).get(result["disease"], {})
            result["description"] = entry.get("description", "")
        end = time.perf_counter()
        result["timing_ms"] = {k: round((b-a)*1000, 3) for k,a,b in [
            ("decode", start, decoded), ("preprocess", decoded, prepared),
            ("features", prepared, extracted), ("network", extracted, inferred),
            ("postprocess", inferred, end), ("total", start, end)]}
        result["inference_ms"] = result["timing_ms"]["network"]
        return result
