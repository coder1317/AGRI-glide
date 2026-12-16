import os, sys, json, csv, time, numpy as np, torch
from tqdm import tqdm
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import set_seed
from torch.utils.data import DataLoader, WeightedRandomSampler
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import Config
from models.hybrid import HybridModel
from data.dataset import HybridDataset
from data.transforms import get_train_transform, get_val_transform
from training.losses import HybridLoss

def load_maps(cfg):
    with open(cfg.LABEL_MAP) as f: lm=json.load(f)
    with open(cfg.CAUSE_MAP) as f: cm=json.load(f)
    with open(cfg.SEVERITY_MAP) as f: sm=json.load(f)
    with open(cfg.BASELINES) as f: bd=json.load(f)
    baselines={k:np.array(v,dtype=np.float32) for k,v in bd["baselines"].items()}
    # normalize label map to name->id (v2 style) already is name->id; keep as is
    return lm, cm, sm, baselines

def main(quick_test=False, epochs=None):
    set_seed(42)
    cfg=Config()
    os.makedirs(cfg.MODELS_DIR, exist_ok=True)
    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[TRAIN] device={device}")
    lm, cm, sm, baselines = load_maps(cfg)
    n_classes=len(lm)
    train_ds=HybridDataset(cfg.DATA_DIR,'train',get_train_transform(),lm,cm,sm,baselines)
    val_ds=HybridDataset(cfg.DATA_DIR,'val',get_val_transform(),lm,cm,sm,baselines)
    test_path=os.path.join(cfg.DATA_DIR,'test')
    test_ds=HybridDataset(cfg.DATA_DIR,'test',get_val_transform(),lm,cm,sm,baselines) if os.path.isdir(test_path) else None
    if quick_test:
        train_ds.samples = train_ds.samples[:64]
        val_ds.samples = val_ds.samples[:32]
        if test_ds is not None:
            test_ds.samples = test_ds.samples[:32]
    counts=train_ds.get_class_counts()
    class_w=torch.from_numpy(np.clip(1.0/(counts.astype(np.float32)+1),0,10))
    sample_w=np.array([1.0/(counts[lm[cls]]+1e-8) for _,cls in train_ds.samples])
    # Upweight low-recall classes
    for i,(_,cls) in enumerate(train_ds.samples):
        if cls in cfg.UPWEIGHT_CLASSES:
            sample_w[i]*=cfg.UPWEIGHT_FACTOR
    sampler=WeightedRandomSampler(torch.from_numpy(sample_w), len(train_ds), replacement=True)
    train_loader=DataLoader(train_ds,batch_size=cfg.BATCH_SIZE,sampler=sampler,num_workers=cfg.NUM_WORKERS,pin_memory=False,drop_last=True)
    val_loader=DataLoader(val_ds,batch_size=cfg.BATCH_SIZE,shuffle=False,num_workers=cfg.NUM_WORKERS)
    model=HybridModel(n_disease=n_classes,n_cause=5,n_severity=4,feat_in=78,width_mult=cfg.WIDTH_MULT).to(device)
    model.count_params()
    crit=HybridLoss(disease_class_weights=class_w.to(device))
    best_vacc=0.0; history=[]
    # Phase1
    for p in model.cnn_branch.parameters(): p.requires_grad=False
    opt=torch.optim.AdamW([{'params':model.feat_branch.parameters(),'lr':cfg.LR_P1},
                           {'params':model.heads.parameters(),'lr':cfg.LR_P1}], weight_decay=cfg.WEIGHT_DECAY)
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=cfg.LR_P1,steps_per_epoch=len(train_loader),epochs=cfg.PHASE1_EPOCHS)
    no_imp=0
    p1_epochs = 2 if quick_test else cfg.PHASE1_EPOCHS
    print("=== PHASE 1 ===")
    for ep in range(1,p1_epochs+1):
        model.train(); tloss=0; tcorrect=0; ttotal=0; t0=time.time()
        pbar=tqdm(train_loader, desc=f"P1 Ep{ep}/{p1_epochs} train", leave=True, dynamic_ncols=True)
        for imgs,feats,d,c,s,h in pbar:
            imgs=imgs.to(device); feats=feats.to(device); d=d.to(device); c=c.to(device); s=s.to(device); h=h.to(device)
            opt.zero_grad()
            do,co,so,sc=model(imgs,feats)
            loss,_=crit(do,co,so,sc,d,c,s,h)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),cfg.GRAD_CLIP); opt.step(); sched.step()
            tloss+=loss.item()*imgs.size(0); tcorrect+=(do.argmax(1)==d).sum().item(); ttotal+=imgs.size(0)
            pbar.set_postfix(loss=f"{tloss/max(ttotal,1):.4f}", acc=f"{tcorrect/max(ttotal,1):.4f}")
        model.eval(); vloss=0; vcorrect=0; vtotal=0
        with torch.no_grad():
            _vpbar=tqdm(val_loader, desc=f"val", leave=True, dynamic_ncols=True)
            for imgs,feats,d,c,s,h in _vpbar:
                imgs=imgs.to(device); feats=feats.to(device); d=d.to(device); c=c.to(device); s=s.to(device); h=h.to(device)
                do,co,so,sc=model(imgs,feats); loss,_=crit(do,co,so,sc,d,c,s,h)
                vloss+=loss.item()*imgs.size(0); vcorrect+=(do.argmax(1)==d).sum().item(); vtotal+=imgs.size(0)
                _vpbar.set_postfix(loss=f"{vloss/max(vtotal,1):.4f}", acc=f"{vcorrect/max(vtotal,1):.4f}")
        row={'epoch':ep,'phase':1,'train_loss':tloss/ttotal,'train_acc':tcorrect/ttotal,'val_loss':vloss/vtotal,'val_acc':vcorrect/vtotal,'time':round(time.time()-t0,1)}
        history.append(row)
        print(f"[P1] ep{ep} train_acc={row['train_acc']:.4f} val_acc={row['val_acc']:.4f}")
        if row['val_acc']>=best_vacc:
            best_vacc=row['val_acc']; torch.save({'epoch':ep,'val_acc':best_vacc,'model_state_dict':model.state_dict(),'config':{'n_classes':n_classes}}, cfg.CHECKPOINT); no_imp=0
        else: no_imp+=1
        if no_imp>=cfg.EARLY_STOP_P1: break
    # Phase2
    for p in model.cnn_branch.parameters(): p.requires_grad=True
    opt=torch.optim.AdamW([{'params':model.cnn_branch.parameters(),'lr':cfg.LR_P2_CNN},
                           {'params':model.feat_branch.parameters(),'lr':cfg.LR_P2_HEAD},
                           {'params':model.heads.parameters(),'lr':cfg.LR_P2_HEAD}], weight_decay=cfg.WEIGHT_DECAY)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=cfg.PHASE2_EPOCHS)
    no_imp=0
    p2_epochs = 2 if quick_test else cfg.PHASE2_EPOCHS
    print("=== PHASE 2 ===")
    for ep in range(1,p2_epochs+1):
        model.train(); tloss=0; tcorrect=0; ttotal=0; t0=time.time()
        pbar=tqdm(train_loader, desc=f"P2 Ep{ep}/{p2_epochs} train", leave=True, dynamic_ncols=True)
        for imgs,feats,d,c,s,h in pbar:
            imgs=imgs.to(device); feats=feats.to(device); d=d.to(device); c=c.to(device); s=s.to(device); h=h.to(device)
            opt.zero_grad()
            do,co,so,sc=model(imgs,feats)
            loss,_=crit(do,co,so,sc,d,c,s,h)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),cfg.GRAD_CLIP); opt.step()
            tloss+=loss.item()*imgs.size(0); tcorrect+=(do.argmax(1)==d).sum().item(); ttotal+=imgs.size(0)
            pbar.set_postfix(loss=f"{tloss/max(ttotal,1):.4f}", acc=f"{tcorrect/max(ttotal,1):.4f}")
        sched.step()
        model.eval(); vloss=0; vcorrect=0; vtotal=0
        with torch.no_grad():
            _vpbar=tqdm(val_loader, desc=f"val", leave=True, dynamic_ncols=True)
            for imgs,feats,d,c,s,h in _vpbar:
                imgs=imgs.to(device); feats=feats.to(device); d=d.to(device); c=c.to(device); s=s.to(device); h=h.to(device)
                do,co,so,sc=model(imgs,feats); loss,_=crit(do,co,so,sc,d,c,s,h)
                vloss+=loss.item()*imgs.size(0); vcorrect+=(do.argmax(1)==d).sum().item(); vtotal+=imgs.size(0)
                _vpbar.set_postfix(loss=f"{vloss/max(vtotal,1):.4f}", acc=f"{vcorrect/max(vtotal,1):.4f}")
        row={'epoch':ep,'phase':2,'train_loss':tloss/ttotal,'train_acc':tcorrect/ttotal,'val_loss':vloss/vtotal,'val_acc':vcorrect/vtotal,'time':round(time.time()-t0,1)}
        history.append(row)
        print(f"[P2] ep{ep} train_acc={row['train_acc']:.4f} val_acc={row['val_acc']:.4f}")
        if row['val_acc']>=best_vacc:
            best_vacc=row['val_acc']; torch.save({'epoch':ep,'val_acc':best_vacc,'model_state_dict':model.state_dict(),'config':{'n_classes':n_classes}}, cfg.CHECKPOINT); no_imp=0
        else: no_imp+=1
        if no_imp>=cfg.EARLY_STOP_P2: break
    import csv as _csv
    with open(os.path.join(cfg.OUTPUT_DIR,'training_log.csv'),'w',newline='') as f:
        w=_csv.DictWriter(f,fieldnames=history[0].keys()); w.writeheader(); w.writerows(history)
    # --- Evaluate best checkpoint on held-out test set (honest metrics) ---
    if test_ds is not None and os.path.exists(cfg.CHECKPOINT):
        test_loader = DataLoader(test_ds, batch_size=cfg.BATCH_SIZE, shuffle=False, num_workers=cfg.NUM_WORKERS)
        ckpt = torch.load(cfg.CHECKPOINT, map_location=device)
        model.load_state_dict(ckpt['model_state_dict']); model.eval()
        all_preds=[]; all_labels=[]; all_confs=[]
        with torch.no_grad():
            for imgs,feats,d,c,s,h in tqdm(test_loader, desc="test eval", leave=True, dynamic_ncols=True):
                imgs=imgs.to(device); feats=feats.to(device)
                do,co,so,sc=model(imgs,feats)
                preds=do.argmax(1).cpu().tolist()
                all_preds.extend(preds); all_labels.extend(d.tolist())
                probs=torch.softmax(do,dim=1); all_confs.extend(probs.max(1).values.cpu().tolist())
        all_preds=np.array(all_preds); all_labels=np.array(all_labels)
        acc=float((all_preds==all_labels).mean()) if len(all_labels) else 0.0
        # per-class recall
        ncls=len(lm)
        per_class_recall={}
        for ci in range(ncls):
            mask=all_labels==ci
            if mask.sum()>0:
                per_class_recall[ci]=float((all_preds[mask]==ci).mean())
        macro_recall=float(np.mean(list(per_class_recall.values()))) if per_class_recall else 0.0
        low_recall=[{"class":list(lm.keys())[list(lm.values()).index(ci)],"recall":round(r,4)} for ci,r in per_class_recall.items() if r<0.6]
        summary={"best_val_acc":float(best_vacc),"test_accuracy":acc,"macro_recall":macro_recall,
                 "n_classes":ncls,"n_test":int(len(all_labels)),"low_recall_classes":low_recall,
                 "checkpoint_epoch":int(ckpt.get('epoch',-1))}
        with open(os.path.join(cfg.OUTPUT_DIR,'eval_summary.json'),'w') as f:
            json.dump(summary,f,indent=2)
        print(f"[TRAIN] TEST accuracy={acc:.4f} macro_recall={macro_recall:.4f} (n={len(all_labels)})")
    print(f"[TRAIN] best val acc={best_vacc:.4f}; checkpoint={cfg.CHECKPOINT}")
    # save label map copy already exists; ensure n_classes recorded
    with open(os.path.join(cfg.OUTPUT_DIR,'train_summary.json'),'w') as f:
        json.dump({'best_val_acc':best_vacc,'n_classes':n_classes,'device':str(device),'quick_test':quick_test},f,indent=2)

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser(); ap.add_argument('--quick_test',action='store_true'); ap.add_argument('--epochs',type=int,default=None)
    a=ap.parse_args()
    main(quick_test=a.quick_test)