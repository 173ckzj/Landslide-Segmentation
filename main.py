"""Partial code release: reconstructed core implementation and experiment driver.

Keep all four original filenames in one directory. Use Python 3.10+ with a
matched PyTorch/torchvision installation, ultralytics==8.3.203, NumPy, SciPy,
Pillow>=9.1, and albumentations==2.0.8 (training only).

Examples (scale, dimensions, boundary settings are examples, not recovered
historical settings):
  python "main(2).py"
  python "main(2).py" check --scale s
  python "main(2).py" counts --scale m
  python "main(2).py" train split.csv output --scale s --domain loess --size 512 512 --band 2 --tolerance 3
  python "main(2).py" predict output/deploy_42.pt image.png prediction.png

CSV columns: source,sample_id,group_id,split,image,mask. Paths relative to
CSV. One row per original image. Sources Huo, Hu, Hokkaido, Moxizheng.
Use train/val/test, and the original source-relative spatial group IDs.
Supply both sources for the selected domain. No resplitting. Training and
validation use the selected domain(s). Tests are independent per domain.
Specify height and width, inner-band radius and matching tolerance on the
resized mask grid. Scores in JSON are percentages. The validation mIoU
used for checkpoint selection is a fraction. RGB images and single-channel
masks (0/1 or 0/255) are expected. Training uses fresh initialization.

The supplied files do not contain historical weights, historical scores,
private data or external comparison methods. Confirm all run settings
against original records before interpreting new experiments.
"""

import argparse
from importlib import import_module
import hashlib
import csv
import json
import math
import os
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch
from torch.utils.data import DataLoader
from PIL import Image

models = import_module("landslide_seg_ablation(2)")
inference = import_module("landslide_best_inference_class(2)")


class LandslideDataset(torch.utils.data.Dataset):
    def __init__(self, rows, training, seed, size):
        self.rows = rows
        self.size = size
        self.augment = None
        if training:
            import albumentations as A

            self.augment = A.Compose(
                [
                    A.PadIfNeeded(min_height=size[0], min_width=size[1], border_mode=0),
                    A.RandomCrop(height=size[0], width=size[1]),
                    A.HorizontalFlip(p=0.5),
                    A.VerticalFlip(p=0.5),
                    A.ColorJitter(0.3, 0.3, 0.2, 0.05, p=0.5),
                ],
                seed=seed,
            )

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(row["image"]) as source, Image.open(row["mask"]) as mask:
            if source.size != mask.size:
                raise ValueError("Image/mask grid mismatch: " + row["sample_id"])
            image = source.convert("RGB")
            if self.augment is None:
                image = image.resize(self.size[::-1], Image.Resampling.BILINEAR)
                mask = mask.resize(self.size[::-1], Image.Resampling.NEAREST)
            pixels, labels = np.array(image), np.array(mask)
        if labels.ndim != 2 or not np.isin(labels, [0, 1, 255]).all():
            raise ValueError("Invalid binary mask: " + row["sample_id"])
        labels = (labels > 0).astype(np.uint8)
        if self.augment:
            sample = self.augment(image=pixels, mask=labels)
            pixels, labels = sample["image"], sample["mask"]
        return inference.normalize(pixels), torch.from_numpy(np.ascontiguousarray(labels)).long()


SEEDS = (42, 123, 2025, 3407, 5201)
METRICS = ("Precision", "Recall", "F1", "mIoU", "Boundary IoU", "Boundary F1")
DOMAINS = {"loess": ("Huo", "Hu"), "loess_like": ("Hokkaido", "Moxizheng")}
# Train, validation, test. Each pair is (samples, spatial groups).
COUNTS = {
    "Huo": ((16, 16), (3, 3), (5, 5)),
    "Hu": ((214, 214), (46, 46), (47, 47)),
    "Hokkaido": ((270, 135), (57, 29), (59, 30)),
    "Moxizheng": ((366, 183), (78, 39), (79, 40)),
}


def check_manifest(path, selected):
    with open(path, encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    seen_images = set()
    assignments = {}
    samples = set()
    counts = Counter()
    groups = defaultdict(set)
    for row in rows:
        source, sample, group, split = (
            (row.get(k) or "").strip() for k in ("source", "sample_id", "group_id", "split")
        )
        if (
            source not in COUNTS
            or split not in ("train", "val", "test")
            or not group
            or not sample
        ):
            raise ValueError("Invalid manifest entry: " + str(row))
        row.update(source=source, sample_id=sample, group_id=group, split=split)
        if (source, sample) in samples:
            raise ValueError("Duplicate sample: " + sample)
        samples.add((source, sample))
        if source in selected:
            for field in ("image", "mask"):
                location = (Path(path).parent / row[field]).resolve()
                if not location.is_file():
                    raise FileNotFoundError(location)
                row[field] = location
            if row["image"] in seen_images or row["image"] == row["mask"]:
                raise ValueError("Duplicate image path or mask identical to image")
            seen_images.add(row["image"])
        if assignments.setdefault((source, group), split) != split:
            raise ValueError(f"Spatial group crosses splits: {source}/{group}")
        counts[source, split] += 1
        groups[source, split].add(group)
    for source in selected:
        expected = COUNTS[source]
        for split, pair in zip(("train", "val", "test"), expected):
            observed = counts[source, split], len(groups[source, split])
            if observed != pair:
                raise ValueError(f"{source}/{split}: observed {observed}, expected {pair}")
    return rows


@torch.no_grad()
def validation_miou(model, loader, device):
    model.eval()
    matrix = torch.zeros(4, dtype=torch.long, device=device)
    for images, masks in loader:
        logits = model(images.to(device))
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Nonfinite validation logits")
        prediction = logits.argmax(1)
        masks = masks.to(device)
        if masks.ndim == 4 and masks.shape[1] == 1:
            masks = masks[:, 0]
        if masks.shape != prediction.shape or not ((masks == 0) | (masks == 1)).all():
            raise ValueError("Expected aligned binary validation masks")
        matrix += torch.bincount((2 * masks.long() + prediction).flatten(), minlength=4)
    tn, fp, fn, tp = matrix.tolist()
    unions = (tp + fp + fn, tn + fp + fn)
    if not min(unions):
        raise ValueError("Validation mIoU undefined for absent class")
    return 0.5 * (tp / unions[0] + tn / unions[1])


def train(args):
    manifest_csv = args.manifest
    domains = tuple(DOMAINS) if args.domain == "both" else (args.domain,)
    if min(args.size) < 32 or not all(
        math.isfinite(x) and x >= 0 for x in (args.band, args.tolerance)
    ):
        raise ValueError(
            "Each side must be >=32 pixels. Use finite nonnegative boundary settings."
        )
    architecture = dict(
        scale=args.scale, variant=args.variant, kappa_max=args.kappa, eta=args.eta
    )
    selected = {source for name in domains for source in DOMAINS[name]}
    rows = check_manifest(manifest_csv, selected)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    config = dict(
        architecture=architecture,
        domains=domains,
        size=args.size,
        boundary_band_px=args.band,
        boundary_tolerance_px=args.tolerance,
        manifest_sha256=hashlib.sha256(Path(manifest_csv).read_bytes()).hexdigest(),
        seeds=SEEDS,
        epochs=100,
        batch_size=4,
        torch=str(torch.__version__),
    )
    (output / "protocol.json").write_text(json.dumps(config, indent=2), encoding="utf8")
    results = defaultdict(list)
    for seed in SEEDS:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        def loader(split, sources):
            subset = [
                row.copy() for row in rows if row["split"] == split and row["source"] in sources
            ]
            training = split == "train"
            dataset = LandslideDataset(subset, training, seed, args.size)
            if not training and len(dataset) != len(subset):
                raise ValueError("Validation/test sample count changed")
            return DataLoader(
                dataset,
                batch_size=4,
                shuffle=training,
                generator=torch.Generator().manual_seed(seed),
            )

        train = loader("train", selected)
        validation = loader("val", selected)
        model = models.build_model(**architecture).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100, eta_min=1e-6)
        best = -math.inf
        path = output / f"deploy_{seed}.pt"
        for epoch in range(1, 101):
            model.train()
            for images, masks in train:
                optimizer.zero_grad(set_to_none=True)
                loss = model.loss(images.to(device), masks.to(device), epoch)["total"]
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite loss: seed {seed}, epoch {epoch}")
                loss.backward()
                optimizer.step()
            schedule.step()
            score = validation_miou(model, validation, device)
            with (output / f"validation_{seed}.csv").open(
                "a", encoding="utf8", newline=""
            ) as log:
                writer = csv.writer(log)
                if epoch == 1:
                    writer.writerow(["epoch", "validation_mIoU"])
                writer.writerow([epoch, score])
            if score > best:
                temporary = path.with_suffix(".tmp")
                torch.save(
                    dict(
                        format="landslide-reference-v1",
                        architecture=architecture,
                        size=args.size,
                        seed=seed,
                        epoch=epoch,
                        validation_miou=score,
                        weights=model.deploy_state(),
                    ),
                    temporary,
                )
                os.replace(temporary, path)
                best = score
        saved = torch.load(path, map_location="cpu", weights_only=True)
        model.bdsc = None
        model.load_state_dict(saved["weights"], strict=True)
        model.eval()
        with torch.inference_mode():
            for name in domains:
                values = inference.evaluate(
                    model, loader("test", DOMAINS[name]), device, args.band, args.tolerance
                )
                record = {key: float(values[key]) for key in METRICS}
                if not all(map(math.isfinite, record.values())):
                    raise ValueError("Missing or nonfinite test metric")
                results[name].append(dict(seed=seed, epoch=saved["epoch"], **record))
        (output / "runs.json").write_text(json.dumps(results, indent=2), encoding="utf8")
        del model, optimizer, schedule, saved, loss
    summary = {}
    for name, records in results.items():
        summary[name] = {}
        for metric in METRICS:
            scores = [record[metric] for record in records]
            summary[name][metric] = {"mean": mean(scores), "sample_std": stdev(scores)}
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    return summary


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command")
    for name in ("check", "counts"):
        sub = commands.add_parser(name)
        sub.add_argument("--scale", choices=list("nsmlx"), default="s")
    training = commands.add_parser("train")
    training.add_argument("manifest", type=Path)
    training.add_argument("output", type=Path)
    training.add_argument("--scale", choices=list("nsmlx"), required=True)
    training.add_argument("--domain", choices=("loess", "loess_like", "both"), required=True)
    training.add_argument("--size", type=int, nargs=2, metavar=("HEIGHT", "WIDTH"), required=True)
    training.add_argument("--band", type=float, required=True)
    training.add_argument("--tolerance", type=float, required=True)
    training.add_argument("--variant", choices=models.NAMES, default="full")
    training.add_argument("--kappa", type=float, default=0.25)
    training.add_argument("--eta", type=float, default=0.40)
    prediction = commands.add_parser("predict")
    prediction.add_argument("checkpoint")
    prediction.add_argument("image")
    prediction.add_argument("output")
    args = parser.parse_args()
    if args.command == "train":
        print(json.dumps(train(args), indent=2))
    elif args.command == "predict":
        inference.LandslideBestModelInference(args.checkpoint).predict(args.image, args.output)
    else:
        scale = getattr(args, "scale", "s")
        if args.command == "counts":
            counts = models.parameter_counts(scale)
        else:
            counts = models.check(scale)
            print("PASS: tensor checks only, no test-set evaluation")
        print(f"Reference YOLO11{scale}, actual deployment parameter counts")
        for name, count in counts.items():
            print(f"{name:12s} {count:12,d}  delta vs baseline: {count-counts['baseline']:+,d}")


if __name__ == "__main__":
    main()
