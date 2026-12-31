"""ResNet-18 in plain PyTorch, with the same module and parameter names as torchvision's `resnet18`, so the checkpoints
are interchangeable (castor has no torchvision).  Architecture: He et al., "Deep Residual Learning" (2015),
https://en.wikipedia.org/wiki/Residual_neural_network ; adapted to 28 px images by the caller (3x3 stride-1 stem, no
max-pool).  Random initialisation only: no pretrained weights.
"""
import torch
import torch.nn as nn


class BasicBlock(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.relu = nn.ReLU(inplace=True)
        self.drop = nn.Identity()  # train_bag.py --block-do puts a dropout here
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.downsample = None
        if stride != 1 or cin != cout:
            self.downsample = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        out = self.drop(self.relu(self.bn1(self.conv1(x))))
        out = self.bn2(self.conv2(out))
        return self.relu(out + (x if self.downsample is None else self.downsample(x)))


class SEBlock(BasicBlock):
    """BasicBlock with channel attention: every channel is scaled by a factor computed from the averages of all channels
    (squeeze-and-excitation, https://arxiv.org/abs/1709.01507)."""

    def __init__(self, cin, cout, stride):
        super().__init__(cin, cout, stride)
        self.se = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(cout, cout // 16), nn.ReLU(inplace=True),
                                nn.Linear(cout // 16, cout), nn.Sigmoid(), nn.Unflatten(1, (cout, 1, 1)))
        self.bn2 = nn.Sequential(self.bn2, Scaled(self.se))
        del self.se


class Scaled(nn.Module):
    """x * f(x)"""

    def __init__(self, f):
        super().__init__()
        self.f = f

    def forward(self, x):
        return x * self.f(x)


class DetailInput(nn.Module):
    """The image plus three fixed views of it as extra channels: what a 3x3 and a 7x7 mean filter remove (fine and coarser texture,
    https://en.wikipedia.org/wiki/High-pass_filter) and the square root of the brightness (dark parts get more contrast)."""

    def forward(self, x):
        blur = [nn.functional.avg_pool2d(x, k, 1, k // 2, count_include_pad=False) for k in (3, 7)]
        return torch.cat([x, 3 * (x - blur[0]), 2 * (x - blur[1]), torch.sqrt(torch.clamp(x + 1.02, min=0)) - 1], 1)  # -1.02 = black


class Bottleneck(BasicBlock):
    """ResNet-50's block: 1x1 to a quarter of the channels, 3x3, 1x1 back."""

    def __init__(self, cin, cout, stride):
        super().__init__(cin, cout, stride)
        q = cout // 4
        self.conv1 = nn.Sequential(nn.Conv2d(cin, q, 1, bias=False), nn.BatchNorm2d(q), nn.ReLU(inplace=True), nn.Conv2d(q, q, 3, stride, 1, bias=False))
        self.bn1 = nn.BatchNorm2d(q)
        self.conv2 = nn.Conv2d(q, cout, 1, bias=False)


class InceptionResBlock(BasicBlock):
    """BasicBlock plus a parallel Inception branch (https://en.wikipedia.org/wiki/Inception_(deep_learning_architecture)):
    1x1, 1x1-3x3, 1x1-5x5 and max-pool-1x1 convolutions, a quarter of the channels each, added to the residual sum."""

    def __init__(self, cin, cout, stride):
        super().__init__(cin, cout, stride)
        q = cout // 4

        def cb(a, b, k, s=1):
            return nn.Sequential(nn.Conv2d(a, b, k, s, k // 2, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True))
        self.branches = nn.ModuleList([cb(cin, q, 1, stride), nn.Sequential(cb(cin, q, 1), cb(q, q, 3, stride)),
                                       nn.Sequential(cb(cin, q, 1), cb(q, q, 5, stride)),
                                       nn.Sequential(nn.MaxPool2d(3, stride, 1), cb(cin, q, 1))])

    def forward(self, x):
        out = self.bn2(self.conv2(self.relu(self.bn1(self.conv1(x)))))
        out = out + torch.cat([b(x) for b in self.branches], 1)
        return self.relu(out + (x if self.downsample is None else self.downsample(x)))


class ResNet18(nn.Module):
    def __init__(self, num_classes=8, in_ch=1, width=64, blocks=(2, 2, 2, 2), block=BasicBlock):
        super().__init__()
        w = width
        self.conv1 = nn.Conv2d(in_ch, w, 3, 1, 1, bias=False)  # 28 px: 3x3 stride-1 stem
        self.bn1 = nn.BatchNorm2d(w)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.Identity()  # no max-pool at 28 px
        chans = [w, 2 * w, 4 * w, 8 * w]
        cin = w
        for i, c in enumerate(chans):
            stride = 1 if i == 0 else 2
            setattr(self, f"layer{i + 1}", nn.Sequential(block(cin, c, stride), *[block(c, c, 1) for _ in range(blocks[i] - 1)]))
            cin = c
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(cin, num_classes)
        for m in self.modules():  # torchvision's initialisation
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        return self.fc(self.avgpool(x).flatten(1))


class Block(nn.Module):
    """Residual block of the small 6-block ResNet (same as in train_cnn.py, same parameter names)."""

    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.b2 = nn.BatchNorm2d(cout)
        self.skip = None if stride == 1 and cin == cout else nn.Sequential(
            nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        h = nn.functional.relu(self.b1(self.c1(x)))
        h = self.b2(self.c2(h))
        return nn.functional.relu(h + (x if self.skip is None else self.skip(x)))


class SmallResNet(nn.Module):
    """train_cnn.py's default network ('small'): 3 stages of width w, 2w, 4w."""

    def __init__(self, w=64):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(1, w, 3, 1, 1, bias=False), nn.BatchNorm2d(w), nn.ReLU())
        self.body = nn.Sequential(Block(w, w, 1), Block(w, w, 1), Block(w, 2 * w, 2), Block(2 * w, 2 * w, 1),
                                  Block(2 * w, 4 * w, 2), Block(4 * w, 4 * w, 1))
        self.head = nn.Linear(4 * w, 8)

    def forward(self, x):
        return self.head(self.body(self.stem(x)).mean((2, 3)))


class DenseLayer(nn.Module):
    """1x1 then 3x3 convolution; the k new channels are appended to the input (https://arxiv.org/abs/1608.06993)."""

    def __init__(self, cin, k):
        super().__init__()
        self.f = nn.Sequential(nn.BatchNorm2d(cin), nn.ReLU(), nn.Conv2d(cin, 4 * k, 1, bias=False),
                               nn.BatchNorm2d(4 * k), nn.ReLU(), nn.Conv2d(4 * k, k, 3, 1, 1, bias=False))

    def forward(self, x):
        return torch.cat([x, self.f(x)], 1)


def dense_net(k, do, num_classes=8, layers=(6, 8, 10, 8)):
    """DenseNet for 28 px: four stages with growth rate k; between stages half the channels and half the size."""
    c, m = 2 * k, [nn.Conv2d(1, 2 * k, 3, 1, 1, bias=False)]
    for i, n in enumerate(layers):
        for _ in range(n):
            m.append(DenseLayer(c, k))
            c += k
        if i < len(layers) - 1:
            m += [nn.BatchNorm2d(c), nn.ReLU(), nn.Conv2d(c, c // 2, 1, bias=False), nn.AvgPool2d(2)]
            c //= 2
    return nn.Sequential(*m, nn.BatchNorm2d(c), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(do), nn.Linear(c, num_classes))


class ViT(nn.Module):
    """Small vision transformer (https://en.wikipedia.org/wiki/Vision_transformer): 4x4 patches, 49 tokens of size w.
    encode(x, keep) sees only the patches listed in keep (n, k): this is how pretrain_mae.py trains it without labels."""

    def __init__(self, w=256, depth=8, patch=4, do=0.0, num_classes=8):
        super().__init__()
        self.patch, n = patch, (28 // patch) ** 2
        self.embed = nn.Linear(patch * patch, w)
        self.pos = nn.Parameter(torch.randn(1, n, w) * 0.02)
        self.blocks = nn.ModuleList(nn.TransformerEncoderLayer(w, w // 32, 4 * w, do / 3, "gelu", batch_first=True, norm_first=True)
                                    for _ in range(depth))
        self.norm = nn.LayerNorm(w)
        self.head = nn.Sequential(nn.Dropout(do), nn.Linear(w, num_classes))

    def patches(self, x):
        return nn.functional.unfold(x, self.patch, stride=self.patch).transpose(1, 2)  # (n, 49, 16)

    def encode(self, x, keep=None):
        t = self.embed(self.patches(x)) + self.pos
        if keep is not None:
            t = t.gather(1, keep[..., None].expand(-1, -1, t.shape[2]))
        for b in self.blocks:
            t = b(t)
        return self.norm(t)

    def forward(self, x):
        return self.head(self.encode(x).mean(1))


class Muon(torch.optim.Optimizer):
    """Momentum whose update is made orthogonal for every convolution (https://kellerjordan.github.io/posts/muon/), so that all
    directions of a layer learn at the same speed; the filters keep a fixed norm.  Every other weight uses AdamW."""

    def __init__(self, conv, rest, lr, wd):
        super().__init__([{"params": conv, "muon": True}, {"params": rest, "muon": False}], {"lr": lr})
        self.wd = wd

    @staticmethod
    def orthogonal(g, steps=3):
        x = g.flatten(1)
        x = x / (x.norm() + 1e-7)
        t = x.shape[0] > x.shape[1]
        x = x.T if t else x
        for _ in range(steps):  # Newton-Schulz: pushes all singular values towards 1
            a = x @ x.T
            b = -4.7750 * a + 2.0315 * a @ a
            x = 3.4445 * x + b @ x
        return (x.T if t else x).reshape(g.shape)

    @torch.no_grad()
    def step(self, closure=None):
        for gr in self.param_groups:
            for p in gr["params"]:
                if p.grad is None:
                    continue
                s = self.state[p]
                if gr["muon"]:
                    m = s.setdefault("m", torch.zeros_like(p))
                    m.mul_(0.6).add_(p.grad)
                    p.mul_(len(p) ** 0.5 / (p.norm() + 1e-7))
                    p.add_(self.orthogonal(p.grad + 0.6 * m), alpha=-gr["lr"])
                else:
                    m, v = s.setdefault("m", torch.zeros_like(p)), s.setdefault("v", torch.zeros_like(p))
                    s["t"] = s.get("t", 0) + 1
                    m.lerp_(p.grad, 0.1)
                    v.lerp_(p.grad ** 2, 0.001)
                    p.mul_(1 - gr["lr"] * self.wd)
                    p.sub_(gr["lr"] * (m / (1 - 0.9 ** s["t"])) / ((v / (1 - 0.999 ** s["t"])).sqrt() + 1e-8))


def plain_net(arch, w=64, do=0.3, block_do=0.0):
    """Small networks with a fully connected head, which see absolute positions (same as in train_plain.py).
    lenet: two 5x5 conv + pool stages;  vgg: five 3x3 convs in three pool stages (https://en.wikipedia.org/wiki/VGGNet)."""
    def cb(a, b, k=3):
        return [nn.Conv2d(a, b, k, padding=k // 2), nn.BatchNorm2d(b), nn.ReLU()]
    if arch == "lenet":
        body, n = [*cb(1, w // 2, 5), nn.MaxPool2d(2), *cb(w // 2, w, 5), nn.MaxPool2d(2)], w * 49
    elif arch == "vgg":
        body, n = [*cb(1, w), *cb(w, w), nn.MaxPool2d(2), *cb(w, 2 * w), *cb(2 * w, 2 * w), nn.MaxPool2d(2),
                   *cb(2 * w, 4 * w), nn.MaxPool2d(2)], 4 * w * 9
    elif arch == "vggd":  # vgg with a second conv in the last stage and a sixth and seventh 3x3 layer
        body, n = [*cb(1, w), *cb(w, w), nn.MaxPool2d(2), *cb(w, 2 * w), *cb(2 * w, 2 * w), nn.MaxPool2d(2),
                   *cb(2 * w, 4 * w), *cb(4 * w, 4 * w), *cb(4 * w, 4 * w), nn.MaxPool2d(2)], 4 * w * 9
    elif arch in ("resnet18", "resnet34", "resnet18pos", "resnet18tv", "resnet18up", "resnet18hi", "resnet18x2", "resnet18inc"):  # with dropout before the last layer
        net = ResNet18(8, 1, width=w, blocks=(3, 4, 6, 3) if arch == "resnet34" else (2, 2, 2, 2),
                       block=InceptionResBlock if arch == "resnet18inc" else BasicBlock)
        net.fc = nn.Sequential(nn.Dropout(do), nn.Linear(8 * w, 8))
        if block_do:
            for b in net.modules():
                if isinstance(b, BasicBlock):
                    b.drop = nn.Dropout2d(block_do)
        if arch == "resnet18pos":  # the head sees all 4x4 positions instead of their average
            net.avgpool = nn.Identity()
            net.fc = nn.Sequential(nn.Dropout(do), nn.Linear(8 * w * 16, 8))
        if arch in ("resnet18tv", "resnet18up"):  # the original stem: 7x7 stride 2, then 3x3 max-pool (up: on 56 px images)
            net.conv1 = nn.Conv2d(1, w, 7, 2, 3, bias=False)
            net.maxpool = nn.MaxPool2d(3, 2, 1)
        if arch == "resnet18hi":  # the second stage keeps 28x28: maps of 28, 28, 14, 7 instead of 28, 14, 7, 4
            net.layer2[0].conv1.stride = net.layer2[0].downsample[0].stride = (1, 1)
        if arch in ("resnet18up", "resnet18x2"):  # x2: the usual 3x3 stem on 56 px images: maps of 56, 28, 14, 7
            net.conv1 = nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear"), net.conv1)
        return net
    elif arch == "resnet18se":
        net = ResNet18(8, 1, width=w, block=SEBlock)
        net.fc = nn.Sequential(nn.Dropout(do), nn.Linear(8 * w, 8))
        return net
    elif arch == "resnet18in":
        net = ResNet18(8, 4, width=w)
        net.conv1 = nn.Sequential(DetailInput(), net.conv1)
        net.fc = nn.Sequential(nn.Dropout(do), nn.Linear(8 * w, 8))
        return net
    elif arch == "resnet50":  # stage outputs 4w, 8w, 16w, 32w, stem w as in the original
        net = ResNet18(8, 1, width=4 * w, blocks=(3, 4, 6, 3), block=Bottleneck)
        net.conv1, net.bn1 = nn.Conv2d(1, w, 3, 1, 1, bias=False), nn.BatchNorm2d(w)
        net.layer1[0] = Bottleneck(w, 4 * w, 1)
        net.fc = nn.Sequential(nn.Dropout(do), nn.Linear(32 * w, 8))
        return net
    elif arch == "wrn":  # a wide ResNet of three stages (28, 14, 7 px), three blocks each (https://arxiv.org/abs/1605.07146)
        net = ResNet18(8, 1, width=w, blocks=(3, 3, 3, 1))
        net.layer4 = nn.Identity()
        net.fc = nn.Sequential(nn.Dropout(do), nn.Linear(4 * w, 8))
        return net
    elif arch == "densenet":  # w = growth rate
        return dense_net(w, do)
    elif arch == "resnet":
        net = SmallResNet(w)
        net.head = nn.Sequential(nn.Dropout(do), nn.Linear(4 * w, 8))
        return net
    elif arch == "vit":
        return ViT(w, do=do)
    else:
        raise ValueError(arch)
    return nn.Sequential(*body, nn.Flatten(), nn.Dropout(do), nn.Linear(n, 512), nn.ReLU(), nn.Dropout(do),
                         nn.Linear(512, 8))
