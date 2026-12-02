"""Portable inference adapter for the explicitly bound V2 checkpoint.

The frozen numerical classes are loaded without historical training runtimes or
drive-letter imports. Predictions are evidence; applying a transform is a
separate, recorded operation. No model/source discovery takes place here.
"""
from __future__ import annotations

import ast
import importlib.util
import json
from pathlib import Path
import sys
import types

from .raster_inference import sha


def _module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _numerical_definitions(name, path, injected):
    """Keep all function/class bodies verbatim; replace only runtime imports."""
    tree = ast.parse(Path(path).read_text(encoding='utf-8-sig'))
    body = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            body.append(node)
        elif isinstance(node, ast.Import) and all(x.name.startswith('torch') for x in node.names):
            body.append(node)
        elif isinstance(node, ast.ImportFrom) and (node.module or '').startswith('torch'):
            body.append(node)
    module = types.ModuleType(name)
    module.__dict__.update(injected)
    sys.modules[name] = module
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), 'exec'), module.__dict__)
    return module


class RetainedAlignment:
    def __init__(self, bundle, device='cuda', chunk=16):
        import torch
        self.root = Path(bundle).resolve()
        self.manifest = json.loads((self.root/'ALIGNMENT_MANIFEST.json').read_text())
        for name, digest in self.manifest['files'].items():
            path = (self.root/name).resolve()
            if not path.is_relative_to(self.root) or sha(path) != digest:
                raise ValueError('Alignment binding mismatch: ' + name)
        original = _module('_retained_v2_original', self.root/'alignment.py')
        support = _module('_retained_v2_support', self.root/'support.py')
        matcher = _numerical_definitions('_retained_v2_matching', self.root/'matching.py', {'original': original})
        v2 = _numerical_definitions('_retained_v2_native', self.root/'matching_v2.py', {
            'original': original, 'OldMatcher': matcher.CostVolumeMatcher,
            'OldPredictor': matcher.CorrespondencePredictor,
            'supported_cell_mass': support.supported_cell_mass,
        })
        cp = torch.load(self.root/self.manifest['checkpoint'], map_location='cpu')
        if cp['successful_updates_each'] != 3634:
            raise ValueError('Unexpected V2 checkpoint step')
        self.model = v2.CorrespondencePredictor(original.AlignmentConfig(**cp['config']), chunk=chunk)
        self.model.load_state_dict(cp['models']['M_CORR'], strict=True)
        self.model.to(device).eval().requires_grad_(False)
        self.device = device
        self.calls = 0
        self.instances = 0

    def predict(self, hr, lr, masks, source_valid, reference_valid):
        """Original normalized tensor protocol, one context and N instances."""
        import torch
        tensors = [torch.as_tensor(x, dtype=torch.float32, device=self.device)
                   for x in (hr, lr, masks, source_valid, reference_valid)]
        with torch.inference_mode():
            prediction = self.model(*tensors[:3], source_valid=tensors[3], lr_valid=tensors[4])
        self.calls += 1
        self.instances += tensors[2].shape[1]
        return prediction
