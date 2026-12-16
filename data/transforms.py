"""Transforms implemented with numpy/cv2 to avoid PIL/torchvision dependency."""
import numpy as np, cv2, torch

def _base(img_rgb):
    img = cv2.resize(img_rgb, (256,256)).astype(np.float32)/255.0
    left=(256-224)//2; top=(256-224)//2
    img=img[top:top+224, left:left+224]
    mean=np.array([0.485,0.456,0.406]); std=np.array([0.229,0.224,0.225])
    img=(img-mean)/std
    return torch.from_numpy(img.transpose(2,0,1)).float()

def get_train_transform():
    def fn(img):
        # img: PIL or ndarray
        arr = np.array(img) if not isinstance(img,np.ndarray) else img
        # simple augments via cv2/numpy
        if np.random.rand()<0.5: arr=np.fliplr(arr).copy()
        if np.random.rand()<0.2: arr=np.flipud(arr).copy()
        return _base(arr)
    return fn

def get_val_transform():
    def fn(img):
        arr = np.array(img) if not isinstance(img,np.ndarray) else img
        return _base(arr)
    return fn