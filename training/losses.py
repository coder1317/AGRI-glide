import torch, torch.nn as nn, torch.nn.functional as F
class HybridLoss(nn.Module):
    def __init__(self, disease_class_weights=None, w_d=1.0,w_c=0.4,w_s=0.4,w_sc=0.2,label_smooth=0.1):
        super().__init__()
        self.ce_d = nn.CrossEntropyLoss(weight=disease_class_weights, label_smoothing=label_smooth)
        self.ce_c = nn.CrossEntropyLoss(label_smoothing=label_smooth)
        self.ce_s = nn.CrossEntropyLoss(label_smoothing=label_smooth)
        self.mse = nn.MSELoss()
        self.w=(w_d,w_c,w_s,w_sc)
    def forward(self, d_out,c_out,s_out,sc_out, d_lbl,c_lbl,s_lbl,sc_lbl):
        ld=self.ce_d(d_out,d_lbl); lc=self.ce_c(c_out,c_lbl)
        ls=self.ce_s(s_out,s_lbl); lsc=self.mse(sc_out.squeeze(), sc_lbl.squeeze())
        total = self.w[0]*ld + self.w[1]*lc + self.w[2]*ls + self.w[3]*lsc
        return total, {"d":ld.item(),"c":lc.item(),"s":ls.item(),"sc":lsc.item()}