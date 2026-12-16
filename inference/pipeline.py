import os, sys, json, time, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import Config
from models import HybridModel, DeviationEngine
from inference.gate import is_likely_leaf, apply_gate

def _sanitize(obj):
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k,v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(x) for x in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, (np.ndarray,)):
        return obj.tolist()
    return obj

class InferencePipeline:
    def __init__(self):
        self.cfg=Config()
        self.device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model=None; self.engine=None; self.label_map={}; self.cause_map={}; self.severity_map={}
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
            with open(self.cfg.CAUSE_MAP) as f: raw=json.load(f)
            if raw and isinstance(list(raw.values())[0], int):
                # name->id? cause_map original is name->id (0..4). Convert to id->name via known
                self.cause_map = {0:"Fungal",1:"Bacterial",2:"Viral",3:"Pest",4:"Environmental"}
            with open(self.cfg.SEVERITY_MAP) as f: raw=json.load(f)
            self.severity_map = {0:"Healthy",1:"Mild",2:"Moderate",3:"Severe"}
            if os.path.exists(self.cfg.KB_PATH):
                with open(self.cfg.KB_PATH) as f: self.kb=json.load(f)
            if os.path.exists(self.cfg.BASELINES):
                self.engine=DeviationEngine(self.cfg.BASELINES)
            n=len(self.label_map)
            self.model=HybridModel(n_disease=n,n_cause=5,n_severity=4,feat_in=78,width_mult=Config.WIDTH_MULT)
            ckpt=torch.load(self.cfg.CHECKPOINT,map_location=self.device)
            self.model.load_state_dict(ckpt['model_state_dict'])
            self.model.to(self.device).eval()
            self.loaded=True
            print(f"[PIPELINE] loaded model n={n} device={self.device}")
        except Exception as e:
            self.load_error=str(e); self.loaded=False
            print(f"[PIPELINE] load error: {e}")
    def _preprocess_array(self, img_rgb):
        import cv2, torch
        img = cv2.resize(img_rgb, (256,256)).astype(np.float32)/255.0
        left=(256-224)//2; top=(256-224)//2
        img=img[top:top+224, left:left+224]
        mean=np.array([0.485,0.456,0.406]); std=np.array([0.229,0.224,0.225])
        img=(img-mean)/std
        img=img.transpose(2,0,1)
        return torch.from_numpy(img).float()
    def _to_rgb_array(self, image):
        import cv2
        if isinstance(image, (bytes, bytearray)):
            arr = np.frombuffer(image, dtype=np.uint8)
            bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if bgr is None: raise ValueError("could not decode image bytes")
            return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if isinstance(image, np.ndarray):
            if image.ndim==2: return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            if image.shape[2]==4: return cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
            if image.shape[2]==3: return image
        # PIL-like
        try:
            return np.array(image.convert('RGB'))
        except Exception:
            return np.array(image)
    def predict(self, image):
        if not self.loaded:
            return {"success":False,"error":f"Model not loaded: {self.load_error}"}
        img_rgb=self._to_rgb_array(image)
        leaf_ok, gf, qreasons = is_likely_leaf(img_rgb, self.engine)
        img_t=self._preprocess_array(img_rgb).unsqueeze(0).to(self.device)
        vec,health,sig=self.engine.process(img_rgb, "unknown")
        feat_t=torch.from_numpy(vec).unsqueeze(0).float().to(self.device)
        t0=time.perf_counter()
        with torch.no_grad():
            d,c,s,sc=self.model(img_t,feat_t)
            # convert logits to cpu numpy for gate? model.predict uses tensors; call manually
        elapsed=(time.perf_counter()-t0)*1000
        res=self.model.predict(img_t,feat_t,self.label_map,self.cause_map,self.severity_map)
        res["inference_ms"]=round(elapsed,2)
        res["green_fraction"]=round(gf,4)
        res["is_likely_leaf"]=leaf_ok
        res["quality_reasons"]=qreasons
        res["deviation_signature"]=sig
        res["health_score_engine"]=health
        # KB lookup
        kb_key = res["disease"].replace(" ","_")
        kb_entry={}
        for k in self.kb.get("diseases",{}):
            if res["disease"].lower().replace(" ","_") in k.lower():
                kb_entry=self.kb["diseases"][k]; break
        res["pathogen"]=kb_entry.get("pathogen","")
        res["description"]=kb_entry.get("description","")
        res["treatment"]=kb_entry.get("treatment","")
        res["prevention"]=kb_entry.get("prevention","")
        gate=apply_gate(res, leaf_ok=leaf_ok, quality_reasons=qreasons)
        res["gate"]=gate
        if gate["status"]!="OK":
            res["accepted"]=False
        else:
            res["accepted"]=True
        res["success"]=True
        return _sanitize(res)