"""AGRI-Net: custom CNN (from scratch) + deviation-parameter network + multi-task heads.

Designed as a hybrid, patentable architecture:
  Branch A : AGRI-Net CNN (SE/depthwise DFBlocks + CBAM + transformer) -> 256-dim
  Branch B : FeatureBranch over 78-dim deviation vector -> 64-dim
  Merge    : concat -> MultiTaskHead -> disease (61), cause (5), severity (4), health (1)

No pretrained weights: trained from scratch on plant-leaf data.
"""
import torch, torch.nn as nn, torch.nn.functional as F

class SEBlock(nn.Module):
    def __init__(self, channels, reduction=4):
        super().__init__()
        mid=max(channels//reduction,8)
        self.se=nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(channels,mid,bias=False), nn.ReLU(inplace=True),
            nn.Linear(mid,channels,bias=False), nn.Sigmoid())
    def forward(self,x):
        scale=self.se(x).view(x.size(0),x.size(1),1,1); return x*scale

class DFBlock(nn.Module):
    def __init__(self,in_ch,out_ch,stride=1,expand=6):
        super().__init__()
        mid=in_ch*expand
        self.conv=nn.Sequential(
            nn.Conv2d(in_ch,mid,1,bias=False), nn.BatchNorm2d(mid), nn.ReLU6(inplace=True),
            nn.Conv2d(mid,mid,3,stride=stride,padding=1,groups=mid,bias=False), nn.BatchNorm2d(mid), nn.ReLU6(inplace=True),
            nn.Conv2d(mid,out_ch,1,bias=False), nn.BatchNorm2d(out_ch))
        self.se=SEBlock(out_ch,4)
        self.shortcut=nn.Sequential(nn.Conv2d(in_ch,out_ch,1,stride=stride,bias=False),nn.BatchNorm2d(out_ch)) if (stride!=1 or in_ch!=out_ch) else nn.Identity()
    def forward(self,x):
        out=self.se(self.conv(x))+self.shortcut(x)
        return F.relu6(out,inplace=True)

class SpatialAttention(nn.Module):
    def __init__(self,k=7):
        super().__init__()
        self.conv=nn.Sequential(nn.Conv2d(2,1,k,padding=k//2,bias=False), nn.Sigmoid())
    def forward(self,x):
        avg=torch.mean(x,dim=1,keepdim=True); mx=torch.max(x,dim=1,keepdim=True).values
        return x*self.conv(torch.cat([avg,mx],dim=1))

class ChannelAttention(nn.Module):
    def __init__(self,channels,reduction=8):
        super().__init__()
        mid=max(channels//reduction,8)
        self.mlp=nn.Sequential(nn.Flatten(), nn.Linear(channels,mid,bias=False), nn.ReLU(inplace=True), nn.Linear(mid,channels,bias=False))
    def forward(self,x):
        avg=F.adaptive_avg_pool2d(x,1); mx=F.adaptive_max_pool2d(x,1)
        attn=torch.sigmoid(self.mlp(avg)+self.mlp(mx))
        return x*attn.view(x.size(0),x.size(1),1,1)

class CBAMBlock(nn.Module):
    def __init__(self,channels):
        super().__init__(); self.ca=ChannelAttention(channels); self.sa=SpatialAttention()
    def forward(self,x): return self.sa(self.ca(x))

class TransformerBlock(nn.Module):
    def __init__(self,channels,num_heads=1,dropout=0.1):
        super().__init__()
        self.norm1=nn.LayerNorm(channels); self.norm2=nn.LayerNorm(channels)
        self.attn=nn.MultiheadAttention(channels,num_heads,dropout=dropout,batch_first=True)
        self.ff=nn.Sequential(nn.Linear(channels,channels*2), nn.GELU(), nn.Dropout(dropout),
                              nn.Linear(channels*2,channels), nn.Dropout(dropout))
    def forward(self,x):
        B,C,H,W=x.shape; seq=x.flatten(2).permute(0,2,1)
        n=self.norm1(seq); a,_=self.attn(n,n,n); seq=seq+a
        seq=seq+self.ff(self.norm2(seq))
        return seq.permute(0,2,1).view(B,C,H,W)

class AGRINet(nn.Module):
    """Custom CNN backbone (AGRI-Net). width_mult scales channel counts for a larger model."""
    def __init__(self,out_dim=256,dropout=0.35,width_mult=1.0):
        super().__init__()
        wm=width_mult
        c1=int(32*wm); c2=int(64*wm); c3=int(128*wm); c4=int(256*wm); c5=int(512*wm)
        self.stem=nn.Sequential(nn.Conv2d(3,c1,5,stride=2,padding=2,bias=False), nn.BatchNorm2d(c1), nn.ReLU6(inplace=True))
        self.stage1=nn.Sequential(DFBlock(c1,c2,stride=2,expand=4))
        self.stage2=nn.Sequential(DFBlock(c2,c3,stride=2,expand=6), DFBlock(c3,c3,stride=1,expand=6))
        self.stage3=nn.Sequential(DFBlock(c3,c4,stride=2,expand=6), DFBlock(c4,c4,stride=1,expand=6))
        self.stage4=nn.Sequential(DFBlock(c4,c5,stride=2,expand=6))
        self.cbam=CBAMBlock(c5); self.transformer=TransformerBlock(c5,1)
        self.gap=nn.AdaptiveAvgPool2d(1)
        self.head=nn.Sequential(nn.Dropout(dropout), nn.Linear(c5,out_dim), nn.ReLU6(inplace=True), nn.Dropout(dropout*0.5))
        for m in self.modules():
            if isinstance(m,nn.Conv2d):
                nn.init.kaiming_normal_(m.weight,mode='fan_out',nonlinearity='relu')
            elif isinstance(m,(nn.BatchNorm2d,nn.LayerNorm)):
                nn.init.ones_(m.weight); nn.init.zeros_(m.bias)
            elif isinstance(m,nn.Linear):
                nn.init.kaiming_normal_(m.weight,nonlinearity='relu')
                if m.bias is not None: nn.init.zeros_(m.bias)
    def forward(self,x):
        x=self.stem(x); x=self.stage1(x); x=self.stage2(x); x=self.stage3(x); x=self.stage4(x)
        x=self.cbam(x); x=self.transformer(x); x=self.gap(x).flatten(1); return self.head(x)

class FeatureBranch(nn.Module):
    def __init__(self,input_dim=78,dropout=0.25):
        super().__init__()
        self.net=nn.Sequential(
            nn.Linear(input_dim,256,bias=False), nn.ReLU6(inplace=True), nn.BatchNorm1d(256), nn.Dropout(dropout),
            nn.Linear(256,256,bias=False), nn.ReLU6(inplace=True), nn.BatchNorm1d(256), nn.Dropout(dropout),
            nn.Linear(256,128,bias=False), nn.ReLU6(inplace=True), nn.BatchNorm1d(128), nn.Dropout(dropout*0.6),
            nn.Linear(128,64,bias=False), nn.ReLU6(inplace=True))
    def forward(self,x): return self.net(x)

class MultiTaskHead(nn.Module):
    def __init__(self,in_dim,n_disease,n_cause=5,n_severity=4,dropout=0.4):
        super().__init__()
        self.trunk=nn.Sequential(
            nn.Linear(in_dim,256,bias=False), nn.ReLU6(inplace=True), nn.BatchNorm1d(256), nn.Dropout(dropout),
            nn.Linear(256,128,bias=False), nn.ReLU6(inplace=True), nn.BatchNorm1d(128), nn.Dropout(dropout*0.6))
        self.disease_head=nn.Linear(128,n_disease); self.cause_head=nn.Linear(128,n_cause)
        self.severity_head=nn.Linear(128,n_severity); self.score_head=nn.Sequential(nn.Linear(128,1),nn.Sigmoid())
    def forward(self,x):
        s=self.trunk(x); return self.disease_head(s),self.cause_head(s),self.severity_head(s),self.score_head(s)

class HybridModel(nn.Module):
    def __init__(self,n_disease,n_cause=5,n_severity=4,feat_in=78,dropout_cnn=0.35,dropout_feat=0.25,dropout_merge=0.40,width_mult=1.0):
        super().__init__()
        self.cnn_branch=AGRINet(out_dim=256,dropout=dropout_cnn,width_mult=width_mult)
        self.feat_branch=FeatureBranch(feat_in,dropout_feat)
        self.heads=MultiTaskHead(256+64,n_disease,n_cause,n_severity,dropout_merge)
    def forward(self,image,features):
        cnn=self.cnn_branch(image); feat=self.feat_branch(features)
        return self.heads(torch.cat([cnn,feat],dim=1))
    def predict(self,image,features,label_map,cause_map,severity_map):
        self.eval()
        with torch.no_grad():
            d,c,s,sc=self.forward(image,features)
            dp=torch.softmax(d,dim=1).squeeze(); cp=torch.softmax(c,dim=1).squeeze(); sp=torch.softmax(s,dim=1).squeeze()
            dis_id=int(dp.argmax()); cau_id=int(cp.argmax()); sev_id=int(sp.argmax())
            top5=[{"disease":label_map.get(int(i),str(i)),"confidence":round(float(dp[i]),4)} for i in dp.argsort(descending=True)[:5]]
        return {"disease":label_map.get(dis_id,f"Class_{dis_id}"),"disease_conf":round(float(dp[dis_id]),4),
                "cause":cause_map.get(cau_id,"Unknown"),"cause_conf":round(float(cp[cau_id]),4),
                "severity":severity_map.get(sev_id,"Unknown"),"severity_conf":round(float(sp[sev_id]),4),
                "health_score":round(float(sc.squeeze())*100,1),"top5":top5}
    def count_params(self):
        total=sum(p.numel() for p in self.parameters())
        print(f"AGRI-Net params: {total:,} (~{total/1e6:.2f}M)"); return total