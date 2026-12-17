import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from inference.gate import apply_gate, is_likely_leaf

def test_low_conf_rejected():
    r={"disease_conf":0.1,"disease":"x"}
    g=apply_gate(r, leaf_ok=True)
    assert g["status"]=="UNKNOWN"

def test_high_conf_accepted():
    r={"disease_conf":0.9,"disease":"x"}
    g=apply_gate(r, leaf_ok=True)
    assert g["status"]=="OK"

def test_none():
    g=apply_gate(None)
    assert g["status"]=="ERROR"

def test_leaf_reject():
    img=np.zeros((64,64,3),dtype=np.uint8)  # no green
    ok,gf,reasons=is_likely_leaf(img)
    assert ok is False

def test_uniform_green_is_blurry():
    img=np.zeros((64,64,3),dtype=np.uint8); img[:,:,1]=200
    ok,gf,reasons=is_likely_leaf(img)
    assert not ok and "blurry" in reasons

def test_leaf_accept():
    img = np.zeros((64,64,3), dtype=np.uint8)
    img[:,:,1] = np.random.default_rng(42).integers(90, 220, (64,64))
    ok, gf, reasons = is_likely_leaf(img)
    assert ok and gf > 0.5

if __name__=="__main__":
    for fn in [test_low_conf_rejected,test_high_conf_accepted,test_none,test_leaf_reject,test_leaf_accept]:
        fn(); print("PASS", fn.__name__)