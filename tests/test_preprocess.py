import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
def test_transform_import():
    from data.transforms import get_val_transform
    t=get_val_transform()
    assert t is not None
def test_pipeline_to_array():
    import numpy as np
    from inference.pipeline import InferencePipeline
    p=InferencePipeline.__new__(InferencePipeline)
    arr=np.zeros((10,10,3),dtype=np.uint8)
    out=p._to_rgb_array(arr)
    assert out.shape==(10,10,3)
if __name__=="__main__":
    test_transform_import(); print("PASS import")
    test_pipeline_to_array(); print("PASS array")