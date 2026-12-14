"""One offline forward per retained checkpoint. This is not an accuracy test."""
import argparse
import json
from pathlib import Path
import numpy as np
import rasterio
from rasterio.windows import Window
from urban_monitor.submeter.raster_alignment import RetainedAlignment
from urban_monitor.submeter.raster_inference import RetainedModels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bindings", type=Path)
    parser.add_argument("image", type=Path)
    args = parser.parse_args()
    with rasterio.open(args.image) as src:
        rgb = src.read([1, 2, 3], window=Window(0, 0, 256, 256), boundless=True)
    tile = np.moveaxis(rgb, 0, -1).copy()
    detector = RetainedModels(args.bindings / "portable_models", batch=1)
    roof = detector.roof_batch([tile])
    facade = detector.facade_batch([tile])
    assert roof.shape == facade.shape == (1, 256, 256)
    del detector
    import torch
    torch.cuda.empty_cache()
    torch.use_deterministic_algorithms(False)
    alignment = RetainedAlignment(args.bindings / "portable_alignment")
    valid = np.ones((1, 1, 256, 256), dtype=np.float32)
    mask = np.zeros_like(valid)
    mask[:, :, 64:128, 64:128] = 1
    hr = rgb[None].astype(np.float32) / 255
    pred = alignment.predict(hr, hr[:, :, ::4, ::4], mask, valid, valid[:, :, ::4, ::4])
    delta = pred["resolved_total_shift_px"]
    assert delta is not None and torch.isfinite(delta).all()
    print(json.dumps(dict(gpu=torch.cuda.get_device_name(), B0=list(roof.shape), E3=list(facade.shape),
                          V2=list(delta.shape), synthetic_reference=True, accuracy_test=False)))


if __name__ == "__main__":
    main()
