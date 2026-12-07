from torch import nn
import torch.nn.functional as F


class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.stride, self.pad = (stride, (out_channels - in_channels) // 2)

    def forward(self, x):
        r = self.bn2(self.conv2(F.relu(self.bn1(self.conv1(x)))))
        skip = x[:, :, ::self.stride, ::self.stride]
        if self.pad:
            skip = F.pad(skip, (0, 0, 0, 0, self.pad, self.pad))
        pre = r + skip
        return (F.relu(pre), pre)


# maps[0]16 × 32 × 32  maps[1]32 × 16 × 16  maps[2]64 × 8 × 8  vec64
class ResNet(nn.Module):
    def __init__(self, depth=32, classes=100):
        super().__init__()
        self.depth = depth
        self.stem = nn.Sequential(
            nn.Conv2d(3, 16, 3, 1, 1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU())
        self.stages = nn.ModuleList()
        in_channels = 16
        for c in (16, 32, 64):
            blocks = nn.ModuleList()
            for _ in range((depth - 2) // 6):
                blocks.append(Block(in_channels, c, 2 if in_channels != c else 1))
                in_channels = c
            self.stages.append(blocks)

        self.fc = nn.Linear(64, classes)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')

    def forward(self, x, features=False):
        x = self.stem(x)
        fs = []
        pre = []
        for stage in self.stages:
            for block in stage:
                x, p = block(x)
            fs.append(x)
            pre.append(p)
        v = x.mean((2, 3))
        z = self.fc(v)
        return (z, {'maps': fs, 'pre': pre, 'vec': v}) if features else z
