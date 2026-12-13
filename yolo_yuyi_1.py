"""Reference implementation of the revised landslide segmentation method.

Reconstructed from the manuscript and the author's model components.
The original trained weights, data, and historical benchmark results are
not bundled. Use main(2).py for instructions and a functional check.

Architecture decisions that need confirmation against the training archive:
YOLO11 scale, DCAM placement, residual offset head (3x3), SDAR detail
projection (pairwise high-frequency/Sobel mixing then pointwise mixing),
axial neighborhoods within each sampling lattice, central differences for
the edge gradient, and the P5/P3 attachment points of the auxiliary heads.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


class YOLO11Encoder(nn.Module):
    """Instantiate the backbone from the installed Ultralytics YOLO11 YAML."""

    def __init__(self, scale):
        super().__init__()
        from ultralytics.nn.tasks import parse_model, yaml_model_load

        if scale not in ("n", "s", "m", "l", "x"):
            raise ValueError("Unknown YOLO11 scale")
        spec = yaml_model_load("yolo11.yaml")
        spec["scale"] = scale
        spec["head"] = []
        self.blocks, _ = parse_model(spec, ch=3, verbose=False)
        if len(self.blocks) != 11 or any(layer.f != -1 for layer in self.blocks):
            raise RuntimeError("Unexpected backbone layout. Use ultralytics 8.3.203.")
        self.blocks.eval()
        with torch.no_grad():
            features = self(torch.zeros(1, 3, 64, 64))
        self.channels = tuple(feature.shape[1] for feature in features)
        self.blocks.train()

    def forward(self, x):
        features = []
        for i, block in enumerate(self.blocks):
            x = block(x)
            if i in (4, 6, 10):
                features.append(x)
        return tuple(features)


# DCAM: equations (1)-(21)
def lattice_neighbors(rows, cols, start):
    """Pad each adjacency list by repeating its last neighbor (min invariant)."""
    result = []
    for i in range(rows):
        for j in range(cols):
            indices = [
                start + r * cols + c
                for r, c in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1))
                if 0 <= r < rows and 0 <= c < cols
            ]
            result.append(indices + [indices[-1]] * (4 - len(indices)))
    return result


class DCAM(nn.Module):
    def __init__(
        self,
        channels,
        *,
        kappa_max=0.25,
        eta=0.40,
        heads=4,
        mode="full",
        chunk_size=512,
        recompute=True
    ):
        super().__init__()
        if heads < 1 or channels % heads or chunk_size < 1:
            raise ValueError("Use positive chunk size and channels divisible by heads")
        if not (0 < eta < 0.5 and 0 <= kappa_max < min(math.pi / 3, 0.9 / 1.5)):
            raise ValueError("Check geometry constraints (7), (12)")
        if mode not in ("full", "no_curvature", "no_offset", "no_attention"):
            raise ValueError("Unknown DCAM ablation")
        self.mode = mode
        self.kappa_max = kappa_max
        self.eta = eta
        self.heads = heads
        self.dim = channels // heads
        self.chunk_size = chunk_size
        self.recompute = recompute
        self.geometry = nn.Conv2d(channels, 2, 1)
        self.offset = nn.Conv2d(channels, 48, 3, padding=1)
        nn.init.zeros_(self.offset.weight)
        nn.init.zeros_(self.offset.bias)
        self.qkv = nn.Conv2d(channels, 3 * channels, 1, bias=False)
        self.project = nn.Conv2d(channels, channels, 1, bias=False)
        self.strength = nn.Parameter(torch.ones(heads))
        self.log_sigma = nn.Parameter(torch.full((heads,), math.log(0.1)))
        self.register_buffer("arc", torch.linspace(-3, 3, 5).repeat(3))
        self.register_buffer("normal", torch.linspace(-1.5, 1.5, 3).repeat_interleave(5))
        angles = torch.linspace(-math.pi / 4, math.pi / 4, 3).repeat(3)
        radii = torch.linspace(1, 4, 3).repeat_interleave(3)
        self.register_buffer(
            "fan", -radii[:, None] * torch.stack((angles.cos(), angles.sin()), dim=-1)
        )
        neighbors = lattice_neighbors(3, 5, 0) + lattice_neighbors(3, 3, 15)
        self.register_buffer("neighbors", torch.tensor(neighbors))

    def direction_curvature(self, x):
        """Return two B,H,W fields in radians and inverse feature pixels."""
        theta, kappa = self.geometry(x).tanh().unbind(1)
        if self.mode == "no_curvature":
            kappa = kappa * 0
        return theta * math.pi, kappa * self.kappa_max

    def sampling(self, theta, kappa, raw):
        """B,N angles and curvatures, B,N,24,2 raw offsets. All lengths in pixels."""
        angle = kappa[..., None] * self.arc
        along = self.arc * torch.sinc(angle / math.pi) - self.normal * angle.sin()
        across = (
            0.5
            * kappa[..., None]
            * self.arc.square()
            * torch.sinc(angle / (2 * math.pi)).square()
            + self.normal * angle.cos()
        )
        strip = torch.stack((along, across), dim=-1)
        local = torch.cat((strip, self.fan.expand(*theta.shape, 9, 2)), dim=-2)
        tangent = torch.stack((theta.cos(), theta.sin()), dim=-1).unsqueeze(-2)
        normal = torch.stack((-theta.sin(), theta.cos()), dim=-1).unsqueeze(-2)
        base = local[..., :1] * tangent + local[..., 1:] * normal
        distances = torch.linalg.vector_norm(
            base.unsqueeze(-2) - base[..., self.neighbors, :], dim=-1
        )
        bound = self.eta * distances.amin(dim=-1, keepdim=True)
        delta = bound * raw / (1 + torch.linalg.vector_norm(raw, dim=-1, keepdim=True))
        if self.mode == "no_offset":
            delta = torch.zeros_like(delta)
        return base, delta, bound

    def _aggregate(self, q, kv, theta, kappa, raw, centers):
        batch, count, channels = q.shape
        height, width = kv.shape[-2:]
        base, delta, _ = self.sampling(theta, kappa, raw)
        displacement = base + delta
        points = centers[:, None, :] + displacement
        limit = points.new_tensor((width - 1, height - 1))
        valid = ((points >= 0) & (points <= limit)).all(dim=-1)
        scale = limit.clamp_min(1)
        grid = 2 * points / scale - 1
        # Bias-free linear projection commutes with bilinear interpolation.
        sampled = F.grid_sample(kv, grid, mode="bilinear", align_corners=True)
        keys, values = sampled.reshape(batch, 2, self.heads, self.dim, count, 24).unbind(1)
        if self.mode == "no_attention":
            weights = valid[:, None].to(q.dtype)
            weights = weights / weights.sum(-1, keepdim=True).clamp_min(1)
        else:
            queries = q.reshape(batch, count, self.heads, self.dim)
            content = torch.einsum("bnhd,bhdnk->bhnk", queries, keys) / math.sqrt(self.dim)
            distance = (displacement / scale).square().sum(-1)
            prior = self.strength.clamp_min(0) / (
                2 * self.log_sigma.exp().clamp_min(1e-6).square()
            )
            scores = content - prior[None, :, None, None] * distance[:, None]
            mask = valid[:, None]
            scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
            weights = scores.softmax(-1).masked_fill(~mask, 0)
        return (values * weights.unsqueeze(2)).sum(-1).reshape(batch, channels, count)

    def forward(self, x):
        batch, channels, height, width = x.shape
        theta, kappa = self.direction_curvature(x)
        raw = self.offset(x).flatten(2).transpose(1, 2).reshape(batch, -1, 24, 2)
        q, kv = self.qkv(x).split((channels, 2 * channels), dim=1)
        q = q.flatten(2).transpose(1, 2)
        index = torch.arange(height * width, device=x.device)
        centers = torch.stack((index % width, index // width), -1).to(x.dtype)
        tiles = []
        for start in range(0, height * width, self.chunk_size):
            part = slice(start, start + self.chunk_size)
            args = (
                q[:, part],
                kv,
                theta.flatten(1)[:, part],
                kappa.flatten(1)[:, part],
                raw[:, part],
                centers[part],
            )
            if self.recompute and self.training and torch.is_grad_enabled():
                tiles.append(checkpoint(self._aggregate, *args, use_reentrant=False))
            else:
                tiles.append(self._aggregate(*args))
        return x + self.project(torch.cat(tiles, -1).reshape_as(x))


# SDAR: equations (22)-(33)
def resize(x, size):
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


class Scale(nn.Module):
    def __init__(self, channels, neighbors):
        super().__init__()
        hidden = max(channels // 8, 1)
        self.semantic = nn.Sequential(
            nn.Conv2d(channels, channels, 7, padding=3, groups=channels),
            nn.Conv2d(channels, channels, 1),
            nn.SiLU(),
        )
        self.recalibrate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, 1),
            nn.SiLU(),
            nn.Conv2d(hidden, channels, 1),
            nn.Sigmoid(),
        )
        # Fuse each channel with its gradient before mixing channels.
        self.detail = nn.Sequential(
            nn.Conv2d(2 * channels, channels, 1, groups=channels),
            nn.Conv2d(channels, channels, 1),
            nn.SiLU(),
        )
        self.gate = nn.Conv2d(3 * channels + 2, 2, 1)
        self.cross = nn.Conv2d(2 * (1 + neighbors), 2, 1)
        self.out = nn.Conv2d(channels, channels, 1)
        self.gamma = nn.Parameter(torch.ones(()))

    def branches(self, x, kernels):
        semantic = self.semantic(x)
        semantic = semantic * self.recalibrate(semantic)
        high = x - F.avg_pool2d(x, 3, stride=1, padding=1, count_include_pad=False)
        padded = F.pad(x.flatten(0, 1).unsqueeze(1), (1, 1, 1, 1), mode="replicate")
        gradients = F.conv2d(padded, kernels)
        edge = torch.linalg.vector_norm(gradients, dim=1).reshape_as(x)
        pairs = torch.stack((high, edge), dim=2).flatten(1, 2)
        return semantic, self.detail(pairs)


class SDAR(nn.Module):
    neighbors = ((1,), (0, 2), (1,))

    def __init__(self, channels, bias_strength=1.0):
        super().__init__()
        if len(channels) != 3 or bias_strength < 0:
            raise ValueError("Supply P3, P4, P5 widths and nonnegative bias")
        self.scales = nn.ModuleList(Scale(c, len(n)) for c, n in zip(channels, self.neighbors))
        self.prior = nn.Conv2d(channels[-1], 1, 1)
        self.bias_strength = bias_strength
        kernel = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]])
        self.register_buffer("sobel", torch.stack((kernel, kernel.T)).unsqueeze(1))

    def forward(self, features, return_gates=False):
        if len(features) != 3:
            raise ValueError("Expected (P3, P4, P5)")
        branches = [layer.branches(x, self.sobel) for layer, x in zip(self.scales, features)]
        prior = self.prior(branches[2][0]).sigmoid()
        initial, biases = [], []
        for x, layer, (semantic, detail) in zip(features, self.scales, branches):
            foreground = resize(prior, x.shape[-2:])
            uncertainty = 4 * foreground * (1 - foreground)
            inputs = torch.cat((x, semantic, detail, foreground, uncertainty), 1)
            initial.append(layer.gate(inputs))
            biases.append(self.bias_strength * torch.cat((1 - uncertainty, uncertainty), 1))

        # Only initial gates are exchanged. No circular dependencies.
        outputs, gates = [], []
        for i, (x, layer) in enumerate(zip(features, self.scales)):
            adjacent = [resize(initial[j], x.shape[-2:]) for j in self.neighbors[i]]
            logits = layer.cross(torch.cat([initial[i]] + adjacent, 1))
            weights = (logits + biases[i]).softmax(1)
            semantic, detail = branches[i]
            fused = weights[:, :1] * semantic + weights[:, 1:] * detail
            outputs.append(x + layer.gamma * layer.out(fused))
            gates.append(weights)
        if return_gates:
            return tuple(outputs), tuple(gates)
        return tuple(outputs)


# BDSC: equations (34)-(47)
def warmup(epoch, total=100, start=10):
    if not 0 <= start < total or not 1 <= epoch <= total:
        raise ValueError("Expected 1-based epoch and start < total")
    if epoch <= start:
        return 0.0
    return 0.5 * (1 - math.cos(math.pi * (epoch - start) / (total - start)))


def dice(prob, target, eps=1e-5):
    overlap = (prob * target).sum((-2, -1))
    size = prob.sum((-2, -1)) + target.sum((-2, -1))
    return (1 - (2 * overlap + eps) / (size + eps)).mean()


def gradient(prob):
    """Central differences with replicated borders for Gamma in Eq. (41)."""
    padded = F.pad(prob[:, None], (1, 1, 1, 1), mode="replicate")[:, 0]
    dx = padded[:, 1:-1, 2:] - padded[:, 1:-1, :-2]
    dy = padded[:, 2:, 1:-1] - padded[:, :-2, 1:-1]
    return torch.linalg.vector_norm(torch.stack((dx, dy), 1), dim=1) / 2


def js_loss(deep, shallow, temperature=2.0):
    log_p = F.log_softmax(deep / temperature, dim=1)
    log_q = F.log_softmax(shallow / temperature, dim=1)
    log_mix = torch.logaddexp(log_p, log_q) - math.log(2)
    divergence = log_p.exp() * (log_p - log_mix) + log_q.exp() * (log_q - log_mix)
    return divergence.sum(1).mean() / (2 * math.log(2))


def main_loss(logits, mask):
    """Returns Eq. (45), binary target, and its training boundary band."""
    if mask.ndim == 4 and mask.shape[1] == 1:
        mask = mask[:, 0]
    if mask.ndim != 3 or logits.shape != (len(mask), 2, *mask.shape[-2:]):
        raise ValueError("Expected aligned two-class logits and binary masks")
    if not ((mask == 0) | (mask == 1)).all():
        raise ValueError("Convert foreground labels to 1 before training")
    target = mask.float()
    dilated = F.max_pool2d(target[:, None], 3, 1, 1)
    eroded = -F.max_pool2d(-target[:, None], 3, 1, 1)
    band = (dilated > eroded)[:, 0].float()
    margin = logits[:, 1].float() - logits[:, 0].float()
    wbce = F.binary_cross_entropy_with_logits(margin, target, weight=1 + 2 * band)
    return wbce + dice(margin.sigmoid(), target), target, band


class BDSC(nn.Module):
    def __init__(self, deep_channels, shallow_channels):
        super().__init__()
        self.deep_head = nn.Conv2d(deep_channels, 2, 1)
        self.shallow_head = nn.Conv2d(shallow_channels, 2, 1)

    def forward(self, logits, deep, shallow, mask, epoch):
        segmentation, target, band = main_loss(logits, mask)
        size = target.shape[-2:]
        zd = F.interpolate(
            self.deep_head(deep).float(), size, mode="bilinear", align_corners=False
        )
        zs = F.interpolate(
            self.shallow_head(shallow).float(), size, mode="bilinear", align_corners=False
        )
        ad, ash = zd.softmax(1)[:, 1], zs.softmax(1)[:, 1]
        labels = target.long()
        auxiliary = F.cross_entropy(zd, labels) + F.cross_entropy(zs, labels)
        auxiliary = auxiliary + 0.5 * (dice(ad, target) + dice(ash, target))
        probability = js_loss(zd, zs)
        difference = (gradient(ad) - gradient(ash)).abs()
        edge = ((band * difference).sum((-2, -1)) / (band.sum((-2, -1)) + 1e-6)).mean()
        total = segmentation + 0.4 * auxiliary + warmup(epoch) * (0.5 * probability + 0.2 * edge)
        return dict(
            total=total,
            segmentation=segmentation,
            auxiliary=auxiliary,
            probability=probability,
            edge=edge,
        )


# Top-down fusion and segmentation head


def conv_block(inputs, outputs, kernel=3, activate=True):
    layers = [
        nn.Conv2d(inputs, outputs, kernel, padding=kernel // 2, bias=False),
        nn.BatchNorm2d(outputs),
    ]
    if activate:
        layers.append(nn.SiLU())
    return nn.Sequential(*layers)


class Fusion(nn.Module):
    """Top-down projection, interpolation, concatenation and C2f-style fusion."""

    def __init__(self, deep, shallow):
        super().__init__()
        half = shallow // 2
        self.reduce = conv_block(deep, shallow, 1)
        self.split = conv_block(2 * shallow, shallow, 1)
        self.branch = nn.Sequential(
            conv_block(half, half), conv_block(half, half, activate=False), nn.SiLU()
        )
        self.merge = conv_block(3 * half, shallow, 1)

    def forward(self, deep, shallow):
        aligned = resize(self.reduce(deep), shallow.shape[-2:])
        first, second = self.split(torch.cat((shallow, aligned), 1)).chunk(2, 1)
        return self.merge(torch.cat((first, second, self.branch(second)), 1))


class LandslideModel(nn.Module):
    """Set dcam_levels=() to omit DCAM. Auxiliary taps here use P5 and P3."""

    def __init__(
        self,
        encoder,
        channels,
        dcam_levels,
        *,
        use_sdar=True,
        use_bdsc=True,
        head_width=256,
        dcam_options=None,
        use_dcnv2=False
    ):
        super().__init__()
        if len(channels) != 3 or any(c < 2 or c % 2 for c in channels):
            raise ValueError("Provide three positive even widths for P3 through P5")
        if not set(dcam_levels).issubset({3, 4, 5}):
            raise ValueError("DCAM levels must be drawn from 3,4,5")
        self.encoder = encoder
        self.channels = tuple(channels)
        if use_dcnv2 and dcam_levels:
            raise ValueError("Choose either DCNv2 or DCAM")
        self.attention = nn.ModuleList(
            DCAM(c, **(dcam_options or {})) if i in dcam_levels else nn.Identity()
            for i, c in enumerate(channels, 3)
        )
        if use_dcnv2:
            self.attention = nn.ModuleList(
                (nn.Identity(), ModulatedConv(channels[1]), ModulatedConv(channels[2]))
            )
        self.recompose = SDAR(channels) if use_sdar else nn.Identity()
        c3, c4, c5 = channels
        self.fuse4 = Fusion(c5, c4)
        self.fuse3 = Fusion(c4, c3)
        self.projection = conv_block(c3, head_width, 1)
        self.head = nn.Sequential(
            conv_block(head_width, head_width),
            conv_block(head_width, head_width // 2),
            nn.Conv2d(head_width // 2, 2, 1),
        )
        self.bdsc = BDSC(c5, c3) if use_bdsc else None

    def _predict(self, images):
        features = self.encoder(images)
        if (
            not isinstance(features, (list, tuple))
            or tuple(x.shape[1] for x in features) != self.channels
        ):
            raise ValueError("Encoder must return three NCHW maps with declared widths")
        pyramid = tuple(layer(x) for layer, x in zip(self.attention, features))
        p3, p4, p5 = self.recompose(pyramid)
        fused = self.fuse3(self.fuse4(p5, p4), p3)
        logits = resize(self.head(self.projection(fused)), images.shape[-2:])
        return logits, p5, p3

    def forward(self, images):
        return self._predict(images)[0]

    def loss(self, images, mask, epoch):
        logits, deep, shallow = self._predict(images)
        if self.bdsc is None:
            return {"total": main_loss(logits, mask)[0]}
        return self.bdsc(logits, deep, shallow, mask, epoch)

    def deploy_state(self):
        return {k: v for k, v in self.state_dict().items() if not k.startswith("bdsc.")}

    def deployment_parameters(self):
        return sum(
            p.numel() for name, p in self.named_parameters() if not name.startswith("bdsc.")
        )


class ModulatedConv(nn.Module):
    """Modulated 3x3 deformable convolution for the DCNv2 control."""

    def __init__(self, channels):
        super().__init__()
        from torchvision.ops import DeformConv2d

        self.params = nn.Conv2d(channels, 27, 3, padding=1)
        nn.init.zeros_(self.params.weight)
        nn.init.zeros_(self.params.bias)
        self.conv = DeformConv2d(channels, channels, 3, padding=1, bias=False)

    def forward(self, x):
        offsets, masks = self.params(x).split((18, 9), dim=1)
        return x + self.conv(x, offsets, masks.sigmoid())
