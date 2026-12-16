import os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import Config
from models.hybrid import HybridModel

def test_forward_shape():
    m=HybridModel(n_disease=5)
    img=torch.randn(2,3,224,224); feat=torch.randn(2,78)
    d,c,s,sc=m(img,feat)
    assert d.shape==(2,5) and c.shape==(2,5) and s.shape==(2,4) and sc.shape==(2,1)

def test_predict():
    m=HybridModel(n_disease=5).eval()
    img=torch.randn(1,3,224,224); feat=torch.randn(1,78)
    lm={i:f"cls{i}" for i in range(5)}
    r=m.predict(img,feat,lm,{0:"F"},{0:"H"})
    assert "disease" in r and "top5" in r and len(r["top5"])==5

if __name__=="__main__":
    for fn in [test_forward_shape,test_predict]:
        fn(); print("PASS", fn.__name__)