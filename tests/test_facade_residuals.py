from contextlib import ExitStack
from types import SimpleNamespace

import numpy as np
from affine import Affine
from rasterio.io import MemoryFile

from urban_monitor.submeter.facade_residuals import clip_facade_residuals
from urban_monitor.submeter.full_delivery import Job, build_object


def footprint():
    kept = np.zeros((75, 100), dtype=bool)
    cut = np.zeros_like(kept)
    kept[12:60, 12:53] = True
    kept[24:26, 53:88] = True
    cut[22:24, 53:88] = True
    kept[49:51, 62:91] = True
    cut[51:54, 60:93] = True
    return kept, cut


def examples(kept, cut):
    roof = np.full(kept.shape, 0.53, dtype="float32")
    roof[12:60, 12:53] = 0.9
    context = np.full_like(roof, 0.47)
    facade = np.full_like(roof, 0.41)
    facade[cut] = 0.93
    return dict(roof=roof, context=context, facade=facade)


def test_prunes_supported_attached_and_detached_ribbons():
    kept, cut = footprint()
    scores = examples(kept, cut)
    shape, receipt = clip_facade_residuals(kept, cut, pixel_spacing=(.27, .28), **scores)
    assert not shape[24:26, 57:88].any()
    assert not shape[49:51, 62:91].any()
    assert shape[12:60, 12:53].all()
    assert not (shape & ~kept).any()
    assert receipt["proposed_parts"] == 2


def test_preserves_supported_narrow_roof_and_background_between_buildings():
    kept, cut = footprint()
    scores = examples(kept, cut)
    scores["roof"][49:51, 62:91] = 0.82
    shape, receipt = clip_facade_residuals(kept, cut, pixel_spacing=(.27, .28), **scores)
    assert shape[49:51, 62:91].all()
    assert not shape[30:42, 53:98].any()
    assert receipt["rejected_pixels"] >= 58


def test_preserves_a_neck_joining_two_roof_cores():
    kept, cut = footprint()
    kept[12:60, 84:98] = True
    cut[22:24, 84:98] = False
    cut[51:54, 84:98] = False
    out, _ = clip_facade_residuals(kept, cut, pixel_spacing=(.27, .28), **examples(kept, cut))
    assert out[24:26, 53:88].all()


def test_an_unrelated_thin_edge_and_coarse_grid_remain_intact():
    kept, cut = footprint()
    out, audit = clip_facade_residuals(kept, np.zeros_like(cut), pixel_spacing=(.27, .28))
    assert np.array_equal(out, kept)
    assert audit["proposed_pixels"] == 0
    out, _ = clip_facade_residuals(kept, cut, pixel_spacing=(1., 1.))
    assert np.array_equal(out, kept)


def test_build_object_uses_the_cleanup_for_geometry_and_audits_same_source():
    kept, cut = footprint()
    evidence = examples(kept, cut)
    with ExitStack() as stack:
        def dataset(values):
            a = values[None] if values.ndim == 2 else values
            memory = stack.enter_context(MemoryFile())
            ds = stack.enter_context(memory.open(driver="GTiff", width=a.shape[2], height=a.shape[1],
                dtype="float32", count=len(a), transform=Affine(.28, 0, 42, 0, -.27, 92)))
            ds.write(a)
            return ds
        j = SimpleNamespace(cfg=dict(facade_residual_cleanup="audit", facade_threshold=.5, tiny_pixels=1),
            aff=Affine(.28, 0, 42, 0, -.27, 92), project=lambda x,y:(x,y),
            area=lambda geom: geom.area * .28 * .27)
        facade = dataset(np.stack([evidence["facade"], np.zeros_like(evidence["facade"])]))
        score = dict(roof=dataset(evidence["roof"]), context2=dataset(evidence["context"]))
        from rasterio.features import shapes
        from shapely.geometry import shape
        from shapely.ops import unary_union
        raw = kept | cut
        polygon = unary_union([shape(g) for g,v in shapes(raw.astype("uint8"), mask=raw) if v])
        a, m, _, _ = build_object(j, "sample", "B0", polygon, score, facade)
        j.cfg["facade_residual_cleanup"] = "apply"
        b, n, _, _ = build_object(j, "sample", "B0", polygon, score, facade)
        assert a.covers(b) and b.area < a.area
        assert a.area == kept.sum()
        assert a.area - b.area == n["stats"]["facade_residuals"]["applied_pixels"]
        assert m["stats"]["facade_residuals"]["proposed_pixels"] == n["stats"]["facade_residuals"]["applied_pixels"]
        assert n["stats"]["removed"] == cut.sum()


def test_rejects_mixing_geometry_recipes_during_resume():
    import sqlite3
    import pytest
    with sqlite3.connect(":memory:") as db:
        db.execute("create table progress(key text primary key,value text)")
        db.execute("create table objects(uid integer primary key)")
        job = SimpleNamespace(db=db, last=lambda k: Job.last(job,k))
        Job.bind_facade_residual_mode(job,"audit")
        Job.bind_facade_residual_mode(job,"audit")
        with pytest.raises(ValueError,match="changed during resume"):
            Job.bind_facade_residual_mode(job,"apply")


def test_local_inference_tiles_keep_a_residue_crossing_the_window_boundary():
    from urban_monitor.submeter.full_delivery import facade_cut_tile
    kept, cut = footprint()
    kept[24:26, 88:] = True
    cut[22:24, 88:] = True
    evidence = examples(kept, cut)
    fixed, receipt = facade_cut_tile(
        evidence["roof"], evidence["facade"], kept | cut, .5, .5,
        context=evidence["context"], mode="apply", spacing=(.27, .28),
    )
    assert fixed[24:26, 53:].all()
    assert not fixed[49:51, 62:91].any()
    assert receipt["applied_pixels"] > 0
