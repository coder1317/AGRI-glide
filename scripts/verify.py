"""Honest verification: run tests, smoke inference, report real metrics. No fabricated scores."""
import os, sys, subprocess, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PY = os.environ.get("PY", "python3")

def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    print("== Running tests ==")
    subprocess.run([PY, "-m", "pytest", "-q"], cwd=root, check=True)
    print("== Smoke inference ==")
    from inference.pipeline import InferencePipeline
    p = InferencePipeline()
    print("model_loaded:", p.loaded, p.load_error)
    img = np.zeros((64,64,3), dtype=np.uint8); img[:,:,1]=np.random.default_rng(42).integers(90,220,(64,64))
    r = p.predict(img, crop="tomato")
    if not r.get("success"):
        raise RuntimeError(r.get("error"))
    print("success:", r.get("success"))
    print("gate:", r.get("gate"))
    print("disease:", r.get("disease"), r.get("disease_conf"))
    print("== Done (no fabricated metrics) ==")

if __name__=="__main__":
    main()