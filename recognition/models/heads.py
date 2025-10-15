
import torch, torch.nn as nn

class ArcFace(nn.Module):
    def __init__(self, emb_size=64, num_classes=100000, margin=0.2, scale=16):
        super().__init__()
        self.W = nn.Parameter(torch.empty(num_classes, emb_size))
        nn.init.xavier_uniform_(self.W)
        self.m, self.s = margin, scale
    def forward(self, z, y):
        W = torch.nn.functional.normalize(self.W)
        z = torch.nn.functional.normalize(z)
        logits = z @ W.t()
        theta = torch.acos(torch.clamp(logits, -1+1e-7, 1-1e-7))
        target = torch.cos(theta + self.m)
        Y = torch.nn.functional.one_hot(y, W.shape[0]).float()
        return (logits * (1 - Y) + target * Y) * self.s
