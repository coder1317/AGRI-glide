import os, numpy as np
import torch
from torch.utils.data import Dataset
from models.deviation import measured_features
from config import IMAGE_SUFFIXES
from data.manifest import PARTS, read_rows, validate
from data.transforms import paired_crop, normalize

class HybridDataset(Dataset):
    def __init__(self, root_dir, split, transform, label_map):
        self.norm = None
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

    @classmethod
    def from_manifest(cls, root_dir, directory, split, label_map):
        if split not in PARTS:
            raise ValueError(f"Not an active partition {split}")
        obj = cls.__new__(cls)
        obj.norm = validate(directory, root_dir, label_map)
        obj.training = split == "train"
        obj.label_map = label_map
        obj.samples = [(os.path.join(root_dir, r["path"]), r["label"])
                       for r in read_rows(directory, split)]
        return obj

    def __len__(self): return len(self.samples)
    def __getitem__(self, idx):
        img_path, cls_name = self.samples[idx]
        import cv2
        bgr = cv2.imread(img_path)
        if bgr is None:
            raise ValueError(f"Unreadable training image {img_path}")
        img_np = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if self.norm is not None:
            img_np = paired_crop(img_np, self.training)
            visual = normalize(img_np, self.norm)
        else:
            visual = self.transform(img_np)
        return (visual, torch.from_numpy(measured_features(img_np)),
                torch.tensor(self.label_map[cls_name], dtype=torch.long))

    def get_class_counts(self):
        n=len(self.label_map); counts=np.zeros(n,dtype=np.int64)
        for _,cn in self.samples: counts[self.label_map[cn]]+=1
        return counts
