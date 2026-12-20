import torch
import torch.nn as nn
import torch.nn.functional as F


class SE(nn.Module):
    def __init__(self, c, r=16):
        super().__init__()
        h = max(c // r, 4)
        self.fc = nn.Sequential(nn.Linear(c, h, bias=False), nn.ReLU(inplace=True),
                                nn.Linear(h, c, bias=False), nn.Sigmoid())

    def forward(self, x):
        b, c = x.shape[:2]
        return x * self.fc(x.mean((2, 3))).view(b, c, 1, 1)


class SepConv(nn.Sequential):
    def __init__(self, i, o):
        super().__init__(nn.Conv2d(i, i, 3, padding=1, groups=i, bias=False), nn.Conv2d(i, o, 1))


class ResidualLite(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.c1, self.b1 = SepConv(i, o), nn.BatchNorm2d(o)
        self.c2, self.b2 = SepConv(o, o), nn.BatchNorm2d(o)
        self.se = SE(o)
        self.shortcut = nn.Sequential(nn.Conv2d(i, o, 1), nn.BatchNorm2d(o))

    def forward(self, x):
        y = F.relu(self.b1(self.c1(x)), inplace=True)
        y = self.se(self.b2(self.c2(y)))
        return F.relu(y + self.shortcut(x), inplace=True)


class MixPoolLite(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.att = nn.Conv2d(c, 1, 1)
        self.branch_mask = nn.Sequential(SepConv(c, c // 2), nn.BatchNorm2d(c // 2), nn.ReLU(inplace=True))
        self.branch_full = nn.Sequential(SepConv(c, c // 2), nn.BatchNorm2d(c // 2), nn.ReLU(inplace=True))

    def forward(self, x, m):
        m = F.adaptive_max_pool2d(m, x.shape[2:]).to(x.dtype)
        a = torch.maximum(torch.sigmoid(self.att(x)), m)
        return torch.cat([self.branch_mask(x * a), self.branch_full(x)], dim=1)


class EncoderLite(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.r1, self.r2, self.mp = ResidualLite(i, o), ResidualLite(o, o), MixPoolLite(o)

    def forward(self, x, m):
        x = self.r2(self.r1(x))
        return F.max_pool2d(self.mp(x, m), 2), x


class DecoderLite(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.r1, self.r2, self.mp = ResidualLite(i + i, o), ResidualLite(o, o), MixPoolLite(o)

    def forward(self, x, skip, m):
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        return self.mp(self.r2(self.r1(torch.cat([x, skip], dim=1))), m)


class FANetLite(nn.Module):
    def __init__(self):
        super().__init__()
        self.e1, self.e2 = EncoderLite(3, 32), EncoderLite(32, 64)
        self.e3, self.e4 = EncoderLite(64, 128), EncoderLite(128, 256)
        self.d1, self.d2 = DecoderLite(256, 128), DecoderLite(128, 64)
        self.d3, self.d4 = DecoderLite(64, 32), DecoderLite(32, 16)
        self.output = nn.Conv2d(16 + 1, 1, kernel_size=1)

    def forward(self, x):
        inputs, m = x
        p1, s1 = self.e1(inputs, m)
        p2, s2 = self.e2(p1, m)
        p3, s3 = self.e3(p2, m)
        p4, s4 = self.e4(p3, m)
        d = self.d1(p4, s4, m)
        d = self.d2(d, s3, m)
        d = self.d3(d, s2, m)
        d = self.d4(d, s1, m)
        return self.output(torch.cat([d, m.to(d.dtype)], dim=1))


class Runner(nn.Module):

    def __init__(self, net, amp):
        super().__init__()
        self.net, self.amp = net, amp

    def forward(self, images, masks):
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.amp):
            return self.net([images, masks])
