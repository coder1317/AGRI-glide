import os, json, numpy as np
import torch
from torch.utils.data import Dataset
from models.deviation import extract_26_params, build_78_vector

class HybridDataset(Dataset):
    def __init__(self, root_dir, split, transform, label_map, cause_map, severity_map, baselines):
        self.transform=transform; self.label_map=label_map; self.cause_map=cause_map
        self.severity_map=severity_map; self.baselines=baselines
        self.samples=[]
        split_dir=os.path.join(root_dir, split)
        for cls_name in sorted(os.listdir(split_dir)):
            cls_path=os.path.join(split_dir, cls_name)
            if not os.path.isdir(cls_path): continue
            if cls_name not in label_map: continue
            for fname in os.listdir(cls_path):
                if fname.lower().endswith(('.jpg','.jpeg','.png','.bmp')):
                    self.samples.append((os.path.join(cls_path,fname), cls_name))
        print(f"[DATASET] {split}: {len(self.samples)} samples")
    def __len__(self): return len(self.samples)
    def __getitem__(self, idx):
        img_path, cls_name = self.samples[idx]
        import cv2
        bgr = cv2.imread(img_path)
        if bgr is None:
            # fallback blank
            img_np = np.zeros((224,224,3),dtype=np.uint8)
        else:
            img_np = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        img_tensor = self.transform(img_np)
        raw = extract_26_params(img_np)
        crop = cls_name.split('___')[0].lower()
        baseline = self.baselines.get(crop, np.zeros(26,dtype=np.float32))
        vec78 = build_78_vector(raw, baseline)
        cdi = float(raw[15]); health = max(0.0, 1.0-cdi)
        dis = torch.tensor(self.label_map[cls_name], dtype=torch.long)
        cau = torch.tensor(self.cause_map[cls_name], dtype=torch.long)
        sev = torch.tensor(self.severity_map[cls_name], dtype=torch.long)
        ht = torch.tensor([health], dtype=torch.float32)
        return img_tensor, torch.tensor(vec78,dtype=torch.float32), dis, cau, sev, ht
    def get_class_counts(self):
        n=len(self.label_map); counts=np.zeros(n,dtype=np.int64)
        for _,cn in self.samples: counts[self.label_map[cn]]+=1
        return counts