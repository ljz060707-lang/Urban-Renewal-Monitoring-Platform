"""Exercise real SECOND inputs and gradients through optional fusion."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from urban_monitor.change.models import build_change_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample", default="00003.png")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(25)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    arrays, hashes = {}, {}
    for folder in ("T1", "T2", "GT_CD"):
        path = args.data / "train" / folder / args.sample
        print(f"Reading {folder}/{args.sample}", flush=True)
        hashes[folder] = hashlib.sha256(path.read_bytes()).hexdigest()
        with Image.open(path) as image:
            arrays[folder] = np.asarray(image.convert("L" if folder == "GT_CD" else "RGB")).copy()
    assert arrays["T1"].shape == arrays["T2"].shape
    assert arrays["GT_CD"].shape == arrays["T1"].shape[:2]
    assert set(np.unique(arrays["GT_CD"])).issubset({0, 1, 255})
    images = [
        torch.from_numpy(arrays[key][:128, :128].transpose(2, 0, 1)).float()[None].to(device) / 255
        for key in ("T1", "T2")
    ]
    target = torch.from_numpy((arrays["GT_CD"][:128, :128] > 0).astype("float32"))[None, None].to(device)
    model = build_change_model({"temporal_fusion": "interleaved_scan", "dropout": 0}).to(device).eval()
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith("temporal_scans."))
    optimizer = torch.optim.Adam(model.temporal_scans.parameters(), lr=0.001)
    losses = []
    for _ in range(3):
        optimizer.zero_grad()
        output = model(*images)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(output["binary_change"], target)
        loss.backward()
        assert torch.isfinite(loss)
        assert all(torch.isfinite(p.grad).all() for p in model.temporal_scans.parameters() if p.grad is not None)
        optimizer.step()
        losses.append(float(loss.detach()))
    assert model.temporal_scans[0].project.weight.grad.abs().sum() > 0
    report = dict(
        device=device, sample=args.sample, source_sha256=hashes, losses=losses,
        output_shapes={key: list(value.shape) for key, value in output.items()},
        optimizer_steps=3, initialization="random; real-data gradient verification only",
        evaluation_completed=False,
    )
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
