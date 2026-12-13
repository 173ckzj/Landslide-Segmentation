"""Strict weight loading, real-image inference and evaluation (Eqs. 48-59).

Region scores pool pixels over one test set. Boundary IoU pools inner-band
intersections and unions. Boundary F1 matches contour points in both
directions by Euclidean distance. Width and tolerance are specified in pixels
on the evaluation grid. Empty pairs contribute zero counts. A completely
undefined metric raises an error rather than supplying an experimental score.
"""

from importlib import import_module
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion, distance_transform_edt
import torch
from torch.nn import functional as F


def normalize(image):
    values = np.asarray(image, dtype=np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    return torch.from_numpy((values - mean) / std).permute(2, 0, 1).contiguous()


def boundary_counts(pred, ref, band_px, tolerance_px):
    """Return pooled counts, never a Dice score on dilated boundary regions."""
    pred = np.asarray(pred, dtype=bool)
    ref = np.asarray(ref, dtype=bool)
    if pred.ndim != 2 or pred.shape != ref.shape:
        raise ValueError("Pair of equal-size 2D masks required")
    if not np.isfinite([band_px, tolerance_px]).all() or min(band_px, tolerance_px) < 0:
        raise ValueError("Use nonnegative finite pixel distances")

    def contour(mask):
        edge = mask & ~binary_erosion(mask, structure=np.ones((3, 3)), border_value=0)
        distances = distance_transform_edt(~edge) if edge.any() else np.full(mask.shape, np.inf)
        return edge, distances, mask & (distances <= band_px)

    predicted, dp, pred_band = contour(pred)
    target, dt, target_band = contour(ref)
    return np.array(
        [
            (pred_band & target_band).sum(),
            (pred_band | target_band).sum(),
            predicted.sum(),
            target.sum(),
            (dt[predicted] <= tolerance_px).sum(),
            (dp[target] <= tolerance_px).sum(),
        ],
        dtype=np.int64,
    )


@torch.inference_mode()
def evaluate(model, loader, device, band_px, tolerance_px):
    model.eval()
    cm = np.zeros(4, dtype=np.int64)
    boundary = np.zeros(6, dtype=np.int64)
    for images, masks in loader:
        logits = model(images.to(device))
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Nonfinite segmentation logits")
        prediction = logits.argmax(1).cpu().numpy()
        actual = masks.cpu().numpy()
        if actual.shape != prediction.shape or not np.isin(actual, [0, 1]).all():
            raise ValueError("Expected aligned [B,H,W] binary masks")
        cm += np.bincount((actual.astype(np.int64) * 2 + prediction).ravel(), minlength=4)
        for p, y in zip(prediction, actual):
            boundary += boundary_counts(p, y, band_px, tolerance_px)
    tn, fp, fn, tp = map(int, cm)
    overlap, union, npred, nref, mp, mr = map(int, boundary)
    if not nref or not (tn + fp + fn):
        raise ValueError("Cannot evaluate all six metrics without both classes")
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn)
    f1 = 2 * tp / (2 * tp + fp + fn)
    miou = 0.5 * (tp / (tp + fp + fn) + tn / (tn + fp + fn))
    bp = mp / npred if npred else 0.0
    br = mr / nref
    bf1 = 2 * bp * br / (bp + br) if bp + br else 0.0
    return {
        "Precision": 100 * precision,
        "Recall": 100 * recall,
        "F1": 100 * f1,
        "mIoU": 100 * miou,
        "Boundary IoU": 100 * overlap / union,
        "Boundary F1": 100 * bf1,
    }


class LandslideBestModelInference:
    """Accepts deployment checkpoints from the accompanying training entry."""

    def __init__(self, checkpoint_path, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if ckpt.get("format") != "landslide-reference-v1":
            raise ValueError(
                "Verify architecture and preprocessing before converting other checkpoints."
            )
        self.size = tuple(ckpt["size"])
        build = import_module("landslide_seg_ablation(2)").build_model
        model = build(**ckpt["architecture"], deploy=True)
        model.load_state_dict(ckpt["weights"], strict=True)
        self.model = model.to(self.device).eval()

    @torch.inference_mode()
    def predict(self, image_path, output_path):
        output = Path(output_path)
        if output.suffix.lower() != ".png" or output.exists():
            raise ValueError("Choose a new PNG output path")
        with Image.open(image_path) as source:
            original = source.size
            rgb = source.convert("RGB").resize(self.size[::-1], Image.Resampling.BILINEAR)
        logits = self.model(normalize(rgb)[None].to(self.device))
        logits = F.interpolate(logits, original[::-1], mode="bilinear", align_corners=False)
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Nonfinite segmentation logits")
        mask = logits.argmax(1)[0].cpu().numpy().astype(np.uint8)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("xb") as stream:
            Image.fromarray(mask * 255).save(stream, format="PNG")
        return mask
