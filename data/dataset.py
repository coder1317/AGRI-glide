import os, numpy as np
import torch
from torch.utils.data import Dataset
from models.deviation import measured_features
from config import IMAGE_SUFFIXES

class HybridDataset(Dataset):
    def __init__(self, root_dir, split, transform, label_map):
        self.transform = transform
        self.label_map = label_map
        self.samples=[]
        split_dir=os.path.join(root_dir, split)
        for cls_name in sorted(os.listdir(split_dir)):
            cls_path=os.path.join(split_dir, cls_name)
            if not os.path.isdir(cls_path): continue
            if cls_name not in label_map: continue
            for fname in sorted(os.listdir(cls_path)):
                if os.path.splitext(fname)[1].lower() in IMAGE_SUFFIXES:
                    self.samples.append((os.path.join(cls_path,fname), cls_name))
        print(f"[DATASET] {split}: {len(self.samples)} samples")
    def __len__(self): return len(self.samples)
    def __getitem__(self, idx):
        img_path, cls_name = self.samples[idx]
        import cv2
        bgr = cv2.imread(img_path)
        if bgr is None:
            raise ValueError(f"Unreadable training image {img_path}")
        img_np = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return (self.transform(img_np), torch.from_numpy(measured_features(img_np)),
                torch.tensor(self.label_map[cls_name], dtype=torch.long))

    def get_class_counts(self):
        n=len(self.label_map); counts=np.zeros(n,dtype=np.int64)
        for _,cn in self.samples: counts[self.label_map[cn]]+=1
        return counts
