
import torch, torch.nn as nn

class TinyPalmNet(nn.Module):
    """Small CNN to keep this repo runnable without torchvision."""
    def __init__(self, in_channels=2, emb=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1), nn.ReLU(True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(True),
            nn.AdaptiveAvgPool2d(1)
        )
        self.fc = nn.Linear(128, emb)

    def forward(self, x):
        f = self.net(x).flatten(1)
        z = nn.functional.normalize(self.fc(f))
        return z

# Keep the original class name for compatibility
class DenseNet161_SE_DropBlock(TinyPalmNet):
    def __init__(self, in_channels=2, embedding_size=64, pretrained=False):
        super().__init__(in_channels=in_channels, emb=embedding_size)
