"""Module ablations and DCAM component controls. See main(2).py for usage."""

from importlib import import_module
import torch

core = import_module("yolo_yuyi_1(2)")

# All variants share an encoder and decoder design. The two auxiliary heads
# are created only during BDSC training. No test labels enter the forward pass.
VARIANTS = {
    "baseline": (),
    "dcam": ("dcam",),
    "sdar": ("sdar",),
    "bdsc": ("bdsc",),
    "dcnv2": ("dcnv2",),
    "dcam_sdar": ("dcam", "sdar"),
    "dcam_bdsc": ("dcam", "bdsc"),
    "sdar_bdsc": ("sdar", "bdsc"),
    "full": ("dcam", "sdar", "bdsc"),
}
INTERNAL = ("no_curvature", "no_offset", "no_attention")
NAMES = tuple(VARIANTS) + INTERNAL


def build_model(scale, variant="full", *, deploy=False, kappa_max=0.25, eta=0.40):
    if variant not in NAMES:
        raise ValueError(f"Unknown variant {variant}")
    mode = variant if variant in INTERNAL else "full"
    parts = VARIANTS["full"] if variant in INTERNAL else VARIANTS[variant]
    encoder = core.YOLO11Encoder(scale)
    return core.LandslideModel(
        encoder,
        encoder.channels,
        (4, 5) if "dcam" in parts else (),
        use_sdar="sdar" in parts,
        use_bdsc="bdsc" in parts and not deploy,
        use_dcnv2="dcnv2" in parts,
        dcam_options={"mode": mode, "kappa_max": kappa_max, "eta": eta},
    )


def parameter_counts(scale):
    counts = {}
    for variant in ("baseline", "dcam", "sdar", "bdsc", "dcam_sdar", "full"):
        model = build_model(scale, variant, deploy=True)
        counts[variant] = sum(p.numel() for p in model.parameters())
        del model
    return counts


def check(scale):
    """CPU structural test only. No experimental data or scores are generated."""
    torch.manual_seed(42)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    model = build_model(scale)
    x = torch.randn(2, 3, 64, 96)
    mask = torch.zeros(2, 64, 96)
    mask[0, 10:40, 15:75] = 1
    losses = model.loss(x, mask, 55)
    losses["total"].backward()
    for name, param in model.named_parameters():
        if param.requires_grad and (param.grad is None or not torch.isfinite(param.grad).all()):
            raise RuntimeError("Missing or nonfinite gradient: " + name)
    with torch.no_grad():
        model.eval()
        deploy = build_model(scale, deploy=True).eval()
        deploy.load_state_dict(model.deploy_state(), strict=True)
        torch.testing.assert_close(model(x), deploy(x))
        _, gates = model.recompose(model.encoder(x), return_gates=True)
        for gate in gates:
            torch.testing.assert_close(gate.sum(1), torch.ones_like(gate[:, 0]))
        for epoch, expected in ((1, 0), (10, 0), (55, 0.5), (100, 1)):
            if abs(core.warmup(epoch) - expected) > 1e-6:
                raise RuntimeError("Invalid consistency schedule")
    counts = parameter_counts(scale)
    if counts["bdsc"] != counts["baseline"] or counts["full"] != counts["dcam_sdar"]:
        raise RuntimeError("Auxiliary parameters leaked into deployment")
    return counts
