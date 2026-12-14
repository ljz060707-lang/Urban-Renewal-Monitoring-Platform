"""Verify or bind the F deployment. Never discover models in city output folders."""
from pathlib import Path
import argparse
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from urban_monitor.production import file_hash, read_yaml, RELEASE
from urban_monitor.submeter.review_backend import bind_review, production_defaults


def verify():
    release = read_yaml(RELEASE)
    base = ROOT.parents[1] / "05_训练记录与模型" / "通用系统绑定" / release["release_id"]
    route = base / "MODEL_ROUTING_F.json"
    routes = json.loads(route.read_text(encoding="utf-8-sig"))
    gpu = ROOT.parent / "运行环境/rsbuilding-win/python.exe"
    host = ROOT.parent / "运行环境/python/cpython-3.13.14-windows-x86_64-none/python.exe"
    if Path(routes["python"]).resolve() != gpu or not gpu.is_file() or not host.is_file():
        raise ValueError("Missing F runtime or wrong interpreter in model routing")
    checks = {Path(k): v for k, v in routes["runtime_bindings"].items()}
    bound = dict(execution_location="local", source_root=str(ROOT), compute_python=str(gpu), api_python=str(host),
                 release_path=str(RELEASE), release_id=release["release_id"], bundle_sha256={})
    model_roles = dict(roof="recognition", facade="facade", alignment="alignment")
    for role, module in model_roles.items():
        expected = release["modules"][module]["checkpoint_sha256"]
        if routes[role]["checkpoint_sha256"] != expected:
            raise ValueError("Unselected checkpoint in " + role)
        checks[Path(routes[role]["checkpoint"])] = expected
    for key, folder, name in [("models_bundle","portable_models","MANIFEST.json"),
                              ("alignment_bundle","portable_alignment","ALIGNMENT_MANIFEST.json")]:
        path = base / folder / name
        info = json.loads(path.read_text(encoding="utf8"))
        bound[key] = str(path.parent)
        bound["bundle_sha256"][key] = file_hash(path)
        for rel, digest in info["files"].items():
            item = (path.parent / rel).resolve()
            if path.parent not in item.parents:
                raise ValueError("Bundle file outside package")
            checks[item] = digest
        if key == "models_bundle":
            for role in ("roof","facade"):
                row = info["models"][role]
                if row["sha256"] != routes[role]["checkpoint_sha256"] or info["files"][row["path"]] != row["sha256"]:
                    raise ValueError("Unexpected portable checkpoint " + role)
        elif info["files"][info["checkpoint"]] != routes["alignment"]["checkpoint_sha256"]:
            raise ValueError("Unexpected V2 checkpoint")
    for path, expected in checks.items():
        if ROOT.parents[1] not in path.resolve().parents or file_hash(path) != expected:
            raise ValueError("Missing or modified F asset " + str(path))
    files = [*sorted((ROOT/"src").rglob("*.py")), RELEASE, ROOT/"run.py",
             ROOT/"configs/system/classes.json", ROOT/release["modules"]["state"]["rules"]]
    pins = {path.relative_to(ROOT).as_posix(): file_hash(path) for path in files}
    bound["source_sha256"] = pins
    summary = dict(full_area_defaults=production_defaults(), release=release["release_id"], routing=str(route), routing_sha256=file_hash(route),
                   model_assets_checked=len(checks), runtime_bindings=len(routes["runtime_bindings"]),
                   source_files=len(pins), source_digest=hashlib.sha256(json.dumps(pins,sort_keys=True).encode()).hexdigest(),
                   bundle_sha256=bound["bundle_sha256"], product_level=release["product_level"])
    return summary, bound


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bind", nargs=2, type=Path, metavar=("NEW_BATCH", "NEW_MANIFEST"))
    args = parser.parse_args()
    summary, bound = verify()
    if args.bind:
        src, dest = args.bind
        cfg = json.loads(src.read_text(encoding="utf-8-sig"))
        if set(cfg).intersection(bound):
            raise ValueError("Use new batch inputs without old code or model bindings")
        if not cfg.get("epochs") or not Path(cfg["root"]).is_absolute():
            raise ValueError("Provide an absolute batch root and epochs")
        root = Path(cfg["root"]).resolve()
        out = (root / cfg["output"]).resolve()
        if root not in out.parents or out.exists():
            raise ValueError("Expected a fresh output folder inside this batch")
        cfg = bind_review(cfg)
        with dest.open("x", encoding="utf-8") as f:
            json.dump({**cfg, **bound}, f, ensure_ascii=False, indent=2)
        summary.update(manifest=str(dest.resolve()), review_mode=cfg["review_mode"])
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
