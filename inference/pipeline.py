import os, sys, json, time, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import Config
from data.transforms import PAIRED_VERSION, get_val_transform, paired_crop, normalize
from data.manifest import validate_norm
from models.deviation import FEATURE_VERSION, measured_features, KNOWN_VERSION, KnownCropEngine, known_labels
from models import HybridModel, DeviationEngine
from inference.gate import is_likely_leaf, apply_gate

class InferencePipeline:
    def __init__(self, checkpoint=None, device=None):
        self.checkpoint = checkpoint or os.getenv("AGRIGLIDE_CHECKPOINT") or Config.CHECKPOINT
        self.cfg=Config()
        self.device=torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        self.crop_model = None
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

    @torch.inference_mode()
    def predict(self, image, crop=None, *, identify_only=False):
        if not self.loaded:
            return {"success": False, "error": f"Model not loaded: {self.load_error}"}
        start = time.perf_counter()
        timings = {}
        result = dict(success=True, accepted=False, timing_ms=timings, experimental=True)

        def finish():
            timings["total"] = round((time.perf_counter() - start) * 1000, 3)
            return result

        try:
            img = self._to_rgb_array(image)
            decoded = time.perf_counter()
            timings["decode"] = round((decoded - start) * 1000, 3)
            if img.shape[0] * img.shape[1] > 4096 * 4096:
                raise ValueError("Provide a smaller leaf crop")
            ok, gf, reasons = is_likely_leaf(img)
            if gf < Config.LEAF_GREEN_MIN:
                reasons.append("insufficient_green")
            checked = time.perf_counter()
            timings["quality"] = round((checked - decoded) * 1000, 3)
            result.update(green_fraction=gf, is_likely_leaf=bool(ok), quality_reasons=reasons)
            if not ok:
                result.update(classification="unknown",
                              gate=apply_gate({}, leaf_ok=False, quality_reasons=reasons))
                return finish()
            if self.crop_model is not None:
                suggestion = self.crop_model.predict(img)
                scores = suggestion["scores"]
                predicted = suggestion["crop"]
                timings["cropnet"] = round((time.perf_counter() - checked) * 1000, 3)
                result.update(predicted_crop=predicted, crop_confidence=scores[predicted],
                              top3_crops=[dict(crop=c, confidence=scores[c])
                                          for c in sorted(scores, key=scores.get, reverse=True)[:3]],
                              crop_warning="Closed set of 15 crops. Confirm the species before relying on results.")
                if identify_only:
                    result.update(accepted=True, gate={"status": "REVIEW", "message": result["crop_warning"]})
                    return finish()
                supplied = bool(crop)
                crop = self.engine.key(crop if supplied else predicted)
                source = "confirmed" if crop == predicted.lower() else "corrected"
                result.update(crop_source=source if supplied else "automatic")
            elif self.version == KNOWN_VERSION:
                crop = self.engine.key(crop)
            selected = time.perf_counter()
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
            result.update(success=False, error=str(exc))
            return finish()
        extracted = time.perf_counter()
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
        result.update(accepted=gate["status"] == "OK", gate=gate, features=self.version,
                      disease_conf=top[0]["confidence"], top3=top[:3], classification="unknown")
        if self.version == KNOWN_VERSION:
            for name, values in zip(("observed", "healthy_reference", "deviation_signature"),
                                    np.split(vec, 3)):
                result[name] = dict(zip(self.engine.names, values.tolist()))
            result["measurement_note"] = (
                "Normalized v4 image features and training medians. Lesion features are "
                "color-based proxies. Signed deviations use the training MAD scale."
            )
            result["crop"] = crop
            if result["accepted"]:
                condition = top[0]["disease"].partition("___")[2].casefold()
                result["classification"] = "healthy" if condition == "healthy" else "diseased"
        if result["accepted"]:
            result.update(disease=top[0]["disease"], top5=top)
            entry = self.kb.get("diseases", {}).get(result["disease"], {})
            result["description"] = entry.get("description", "")
        end = time.perf_counter()
        timings.update({k: round((b-a)*1000, 3) for k,a,b in [
            ("preprocess", selected, prepared),
            ("features", prepared, extracted), ("network", extracted, inferred),
            ("postprocess", inferred, end)]})
        result["inference_ms"] = result["timing_ms"]["network"]
        return finish()
