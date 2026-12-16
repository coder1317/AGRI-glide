import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.deviation import extract_26_params, build_78_vector, DeviationEngine

def test_extract_shape():
    img = np.zeros((64,64,3), dtype=np.uint8)
    img[:,:,1]=200  # green
    v = extract_26_params(img)
    assert v.shape==(26,)
    assert np.all(v>=0) and np.all(v<=1)

def test_build_78():
    raw=np.zeros(26,dtype=np.float32); raw[7]=0.5; raw[8]=0.5; raw[11]=0.5
    base=np.ones(26,dtype=np.float32)*0.3
    v=build_78_vector(raw,base)
    assert v.shape==(78,)
    assert np.all(np.isfinite(v))

def test_engine():
    import json, tempfile
    data={"baselines":{"tomato":list(np.zeros(26))},"n_crops":1}
    p=tempfile.mktemp(suffix=".json")
    with open(p,"w") as f: json.dump(data,f)
    eng=DeviationEngine(p)
    img=np.zeros((32,32,3),dtype=np.uint8); img[:,:,1]=128
    vec,health,sig=eng.process(img,"tomato")
    assert vec.shape==(78,) and isinstance(health,float) and isinstance(sig,dict)
    os.remove(p)

def test_green_fraction():
    img=np.zeros((32,32,3),dtype=np.uint8); img[:,:,1]=200
    import tempfile,json
    p=tempfile.mktemp(suffix=".json")
    with open(p,"w") as f: json.dump({"baselines":{"tomato":list(np.zeros(26))}},f)
    eng=DeviationEngine(p)
    gf=eng.green_fraction(img)
    assert gf>0.5
    os.remove(p)

if __name__=="__main__":
    for fn in [test_extract_shape,test_build_78,test_engine,test_green_fraction]:
        fn(); print("PASS", fn.__name__)