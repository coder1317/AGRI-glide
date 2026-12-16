import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fastapi.testclient import TestClient
from server.app import app

def test_health():
    c=TestClient(app)
    r=c.get("/health")
    assert r.status_code==200
    assert "model_loaded" in r.json()

def test_index():
    c=TestClient(app)
    r=c.get("/")
    assert r.status_code==200
    assert "AGRI-GLIDE" in r.text

if __name__=="__main__":
    test_health(); print("PASS health")
    test_index(); print("PASS index")