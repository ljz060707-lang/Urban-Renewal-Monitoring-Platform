#!/usr/bin/env bash
set -euo pipefail
ROOT="$1"
cd "$ROOT"
python3 -m venv review_runtime
UV="$ROOT/bootstrap/bin/uv"
PY="$ROOT/review_runtime/bin/python"
export UV_HTTP_TIMEOUT=180 UV_LINK_MODE=copy
$UV pip install --python "$PY" --index-url https://mirrors.aliyun.com/pypi/simple/ 'torch==2.6.0' 'torchvision==0.21.0' 'transformers==4.51.3' 'accelerate==1.6.0' 'numpy==1.26.4' pillow modelscope requests rasterio shapely pyproj scipy fiona
$PY - "$ROOT" <<'PY'
import sys,json,hashlib
from pathlib import Path
from modelscope import snapshot_download
root=Path(sys.argv[1]);target=root/'visual_model'
snapshot_download('Qwen/Qwen2.5-VL-7B-Instruct',local_dir=str(target),ignore_patterns=['*.bin','*.gguf'])
files={}
for p in sorted(target.iterdir()):
 if p.is_file() and not p.name.startswith('.'):
  h=hashlib.sha256()
  with p.open('rb') as f:
   for b in iter(lambda:f.read(8<<20),b''):h.update(b)
  files[p.name]=h.hexdigest()
(root/'logs/VISUAL_RUNTIME_READY.json').write_text(json.dumps(dict(model_id='Qwen/Qwen2.5-VL-7B-Instruct',files=files),indent=2))
print('VISUAL_RUNTIME_READY',flush=True)
PY
