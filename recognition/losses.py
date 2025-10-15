
import torch, torch.nn as nn
class CompositeLoss(nn.Module):
    def __init__(self): super().__init__(); self.ce = nn.CrossEntropyLoss()
    def forward(self, logits, y): return self.ce(logits, y)
