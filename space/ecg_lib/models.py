"""1D CNNs for 12-lead ECG, re-implemented after the PTB-XL benchmark (Strodthoff et al. 2021).

Every model is `features` (convolutions, keeps the time axis) followed by `head`
(concat average+max pooling over time, then a small MLP). Keeping the time axis until the head
is what makes 1D Grad-CAM possible, and lets the same network read 2.5 s or 10 s inputs.
Input shape: (batch, leads, time). Output: one logit per class.
"""
import torch
import torch.nn as nn


class ConcatPool(nn.Module):
    def forward(self, x):
        return torch.cat([x.mean(-1), x.amax(-1)], dim=1)


def make_head(c, n_out, hidden=128):
    return nn.Sequential(ConcatPool(), nn.BatchNorm1d(2 * c), nn.Dropout(0.25), nn.Linear(2 * c, hidden),
                         nn.ReLU(inplace=True), nn.BatchNorm1d(hidden), nn.Dropout(0.5), nn.Linear(hidden, n_out))


def conv_bn(ci, co, k, stride=1, act=True, zero_bn=False):
    bn = nn.BatchNorm1d(co)
    if zero_bn:
        nn.init.zeros_(bn.weight)
    layers = [nn.Conv1d(ci, co, k, stride=stride, padding=k // 2, bias=False), bn]
    if act:
        layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


class ECGNet(nn.Module):
    def __init__(self, features, c_out, n_out):
        super().__init__()
        self.features = features
        self.head = make_head(c_out, n_out)

    def forward(self, x):
        return self.head(self.features(x))


# ---- ResNet1d (Wang et al. 2017 style, the benchmark's "resnet1d_wang") ---------------------
class BasicBlock1d(nn.Module):
    def __init__(self, ci, co, ks=(5, 3), stride=1):
        super().__init__()
        self.c1 = conv_bn(ci, co, ks[0], stride)
        self.c2 = conv_bn(co, co, ks[1], act=False)
        self.short = nn.Identity() if (ci == co and stride == 1) else conv_bn(ci, co, 1, stride, act=False)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.c2(self.c1(x)) + self.short(x))


def resnet1d_wang(n_in=12, n_out=5, width=128):
    f = nn.Sequential(conv_bn(n_in, width, 7),
                      BasicBlock1d(width, width), BasicBlock1d(width, width), BasicBlock1d(width, width))
    return ECGNet(f, width, n_out)


# ---- XResNet1d (He et al. 2019 "bag of tricks", 1D) -----------------------------------------
class Bottleneck1d(nn.Module):
    expansion = 4

    def __init__(self, ci, mid, stride=1, ks=5):
        super().__init__()
        co = mid * self.expansion
        self.convs = nn.Sequential(conv_bn(ci, mid, 1), conv_bn(mid, mid, ks, stride),
                                   conv_bn(mid, co, 1, act=False, zero_bn=True))
        short = []
        if stride != 1:
            short.append(nn.AvgPool1d(2, ceil_mode=True))
        if ci != co:
            short.append(conv_bn(ci, co, 1, act=False))
        self.short = nn.Sequential(*short)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.convs(x) + self.short(x))


def xresnet1d(layers, n_in=12, n_out=5, ks=5):
    stem = nn.Sequential(conv_bn(n_in, 32, ks, 2), conv_bn(32, 32, ks), conv_bn(32, 64, ks),
                         nn.MaxPool1d(3, 2, 1))
    blocks, ci = [], 64
    for i, (n, mid) in enumerate(zip(layers, [64, 128, 256, 512])):
        for j in range(n):
            blocks.append(Bottleneck1d(ci, mid, stride=2 if (j == 0 and i > 0) else 1, ks=ks))
            ci = mid * Bottleneck1d.expansion
    return ECGNet(nn.Sequential(stem, *blocks), ci, n_out)


def xresnet1d50(n_in=12, n_out=5):
    return xresnet1d([3, 4, 6, 3], n_in, n_out)


def xresnet1d101(n_in=12, n_out=5):
    return xresnet1d([3, 4, 23, 3], n_in, n_out)


# ---- Inception1d (Ismail Fawaz et al. 2020 "InceptionTime", benchmark settings) -------------
class InceptionBlock1d(nn.Module):
    def __init__(self, ci, nf=32, kss=(39, 19, 9), bottleneck=32):
        super().__init__()
        self.bottleneck = nn.Conv1d(ci, bottleneck, 1, bias=False) if bottleneck and ci > 1 else nn.Identity()
        bc = bottleneck if bottleneck and ci > 1 else ci
        self.convs = nn.ModuleList([nn.Conv1d(bc, nf, k, padding=k // 2, bias=False) for k in kss])
        self.pool_conv = nn.Sequential(nn.MaxPool1d(3, 1, 1), nn.Conv1d(ci, nf, 1, bias=False))
        self.bn_act = nn.Sequential(nn.BatchNorm1d(nf * (len(kss) + 1)), nn.ReLU(inplace=True))

    def forward(self, x):
        b = self.bottleneck(x)
        return self.bn_act(torch.cat([c(b) for c in self.convs] + [self.pool_conv(x)], dim=1))


class InceptionFeatures(nn.Module):
    def __init__(self, n_in, depth=6, nf=32):
        super().__init__()
        c = nf * 4
        self.blocks = nn.ModuleList([InceptionBlock1d(n_in if d == 0 else c, nf) for d in range(depth)])
        self.shorts = nn.ModuleList([conv_bn(n_in if d == 0 else c, c, 1, act=False)
                                     for d in range(depth // 3)])
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        res = x
        for d, blk in enumerate(self.blocks):
            x = blk(x)
            if d % 3 == 2:
                x = self.act(x + self.shorts[d // 3](res))
                res = x
        return x


def inception1d(n_in=12, n_out=5):
    return ECGNet(InceptionFeatures(n_in), 128, n_out)


# ---- CNN + Transformer hybrid ------------------------------------------------------------------
class SinusoidalPE(nn.Module):
    """Fixed sine/cosine position code, so the model accepts any input length (2.5 s or 10 s)."""

    def __init__(self, d):
        super().__init__()
        self.d = d

    def forward(self, x):                      # x: (B, T, d)
        T = x.shape[1]
        pos = torch.arange(T, device=x.device, dtype=torch.float32)[:, None]
        div = torch.exp(torch.arange(0, self.d, 2, device=x.device, dtype=torch.float32)
                        * (-torch.log(torch.tensor(10000.0)) / self.d))
        pe = torch.zeros(T, self.d, device=x.device)
        pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
        return x + pe


class ConvTransformerFeatures(nn.Module):
    """A conv stem turns 100 Hz samples into 25 Hz 'tokens' (each sees ~150 ms: a QRS complex),
    then self-attention lets every token look at every other (e.g. compare all beats)."""

    def __init__(self, n_in, d=128, layers=4, heads=4):
        super().__init__()
        self.stem = nn.Sequential(conv_bn(n_in, 64, 7, 2), BasicBlock1d(64, d, stride=2))
        self.pe = SinusoidalPE(d)
        enc = nn.TransformerEncoderLayer(d, heads, dim_feedforward=2 * d, dropout=0.1,
                                         batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc, layers, enable_nested_tensor=False)

    def forward(self, x):
        h = self.stem(x).transpose(1, 2)        # (B, T/4, d)
        return self.encoder(self.pe(h)).transpose(1, 2)   # back to (B, d, T/4)


def conv_transformer(n_in=12, n_out=5):
    return ECGNet(ConvTransformerFeatures(n_in), 128, n_out)


MODELS = {"resnet1d_wang": resnet1d_wang, "conv_transformer": conv_transformer, "xresnet1d50": xresnet1d50,
          "xresnet1d101": xresnet1d101, "inception1d": inception1d}


def build(name, n_in=12, n_out=5):
    return MODELS[name](n_in=n_in, n_out=n_out)


def n_params(m):
    return sum(p.numel() for p in m.parameters())
