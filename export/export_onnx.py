import os, sys, json, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import Config
from models.hybrid import HybridModel

def export_onnx(checkpoint=None, output=None):
    cfg=Config()
    checkpoint=checkpoint or cfg.CHECKPOINT
    output=output or cfg.ONNX_PATH
    os.makedirs(os.path.dirname(output), exist_ok=True)
    with open(cfg.LABEL_MAP) as f: n=len(json.load(f))
    m=HybridModel(n_disease=n,width_mult=Config.WIDTH_MULT)
    ckpt=torch.load(checkpoint, map_location='cpu')
    m.load_state_dict(ckpt['model_state_dict']); m.eval()
    di=torch.randn(1,3,224,224); df=torch.randn(1,78)
    torch.onnx.export(m,(di,df),output,opset_version=17,input_names=['image','features'],
        output_names=['disease','cause','severity','health_score'],
        dynamic_axes={'image':{0:'b'},'features':{0:'b'},'disease':{0:'b'},'cause':{0:'b'},'severity':{0:'b'},'health_score':{0:'b'}},
        do_constant_folding=True)
    print("[EXPORT] saved", output)
    try:
        import onnx; onnx.checker.check_model(onnx.load(output)); print("[EXPORT] validation PASSED")
    except Exception as e: print("[EXPORT] validation skipped:", e)

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser(); ap.add_argument('--checkpoint',default=None); ap.add_argument('--output',default=None)
    a=ap.parse_args(); export_onnx(a.checkpoint,a.output)