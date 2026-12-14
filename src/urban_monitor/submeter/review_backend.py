"""OpenAI-compatible vision adjudication. No network access during planning."""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

KEY = "URBAN_VISION_API_KEY"
ENDPOINT = "URBAN_VISION_API_ENDPOINT"
MODEL = "URBAN_VISION_API_MODEL"
DEFAULT_MODE = "api"
REVIEW_STAGES = ("object_review", "geometry_review", "event_review")


def production_defaults():
    return dict(review_mode=DEFAULT_MODE, review_stages=list(REVIEW_STAGES),
                facade_residual_cleanup="audit", provider_config=[ENDPOINT, MODEL],
                runtime_key=KEY)


def bind_review(inputs):
    """Resolve new production settings once. Never look up a different provider on resume."""
    cfg = dict(inputs)
    cfg.setdefault("review_mode", DEFAULT_MODE)
    mode = review_mode(cfg)
    cfg["review_mode"] = mode
    if any(k in cfg for k in ("api_key", "review_api_key", KEY)):
        raise ValueError("Keep credentials outside the batch. Use " + KEY)
    if mode == "api":
        if "review_api" not in cfg:
            cfg["review_api"] = dict(endpoint=os.environ.get(ENDPOINT), model=os.environ.get(MODEL))
        cfg["review_api"] = api_settings(cfg)
        cfg.setdefault("facade_residual_cleanup", production_defaults()["facade_residual_cleanup"])
    elif mode == "local" and not all(cfg.get(k) for k in ("review_python", "visual_receipt", "visual_model")):
        raise ValueError("Missing local visual model bindings")
    return cfg


def review_mode(cfg):
    # Pre-API sealed manifests relied on local weights without a mode field.
    legacy = "review_api" not in cfg and any(
        k in cfg for k in ("visual_receipt", "visual_model", "source_sha256"))
    mode = cfg.get("review_mode", "local" if legacy else DEFAULT_MODE)
    if mode == "visual":  # inherited local manifests
        mode = "local"
    if mode not in ("local", "api", "deterministic"):
        raise ValueError("review_mode must be local, api or deterministic")
    return mode


def api_settings(cfg, *, require_key=False):
    opts = cfg.get("review_api")
    if not isinstance(opts, dict) or set(opts) - {"endpoint", "model", "timeout_seconds", "retries"}:
        raise ValueError("Invalid review_api configuration. Keep credentials in " + KEY)
    url = opts.get("endpoint")
    if not isinstance(url, str) or not url or not opts.get("model"):
        raise ValueError(f"Provide review_api.endpoint and model, or set {ENDPOINT} and {MODEL} before bind")
    parsed = urlsplit(url)
    if (parsed.scheme != "https" or not parsed.hostname or parsed.username is not None
            or parsed.query or parsed.fragment or not parsed.path.endswith("/chat/completions")
            or any(x.isspace() for x in url) or "\\" in url):
        raise ValueError("Expected HTTPS chat/completions endpoint without credentials or query")
    model = opts.get("model")
    if not isinstance(model, str) or not model.strip() or model != model.strip():
        raise ValueError("Set review_api.model to the provider's exact vision model ID")
    timeout, retries = opts.get("timeout_seconds", 60), opts.get("retries", 1)
    if type(timeout) is not int or not 1 <= timeout <= 300 or type(retries) is not int or not 0 <= retries <= 3:
        raise ValueError("Expected timeout_seconds 1..300 and retries 0..3")
    if cfg.get("visual_workers", 1) != 1:
        raise ValueError("API mode does not use local visual_workers. Set visual_workers to 1")
    if model == "REPLACE_WITH_PROVIDER_MODEL_ID":
        raise ValueError("Replace the example review_api.model before binding")
    if require_key and not os.environ.get(KEY, "").strip():
        raise ValueError("Missing environment variable " + KEY)
    return dict(endpoint=url, model=model, timeout_seconds=timeout, retries=retries)


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def _send(settings, payload):
    request = Request(settings["endpoint"], data=json.dumps(payload).encode(), headers={
        "Content-Type": "application/json", "Authorization": "Bearer " + os.environ[KEY].strip()
    })
    opener = build_opener(_NoRedirect())
    for attempt in range(settings["retries"] + 1):
        try:
            with opener.open(request, timeout=settings["timeout_seconds"]) as response:
                blob = response.read(1_048_577)
            if len(blob) > 1_048_576:
                raise ValueError("oversized response")
            return json.loads(blob)["choices"][0]["message"]["content"]
        except HTTPError as error:
            code = error.code
            if error.fp is not None:
                error.fp.close()
            if code not in (429, 500, 502, 503, 504) or attempt == settings["retries"]:
                raise RuntimeError(f"Vision API HTTP {code}. Resume from saved evidence") from None
            time.sleep(2 ** attempt)
        except (URLError, OSError):
            raise RuntimeError("Vision API transport failure. Check connection before resuming") from None
        except (IndexError, KeyError, TypeError, ValueError):
            raise RuntimeError("Invalid vision API envelope") from None


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _parse(raw, kind, prompt):
    from .visual_review import parse_review
    try:
        answer = json.loads(raw)
        if not isinstance(answer, dict) or type(answer.get("confidence")) not in (int, float):
            raise ValueError()
        fields = {"reason", "confidence"} | ({"candidate_class", "roof_coverage"} if kind == "object" else {"state"})
        if set(answer) != fields or not isinstance(answer["reason"], str) or not answer["reason"].strip():
            raise ValueError()
        return parse_review(raw, kind, prompt)
    except (ValueError, KeyError, TypeError, AttributeError):
        raise RuntimeError("Invalid vision API verdict. No business state assigned") from None


class ApiReviewer:
    def __init__(self, job, stage=None):
        if stage is not None and stage not in REVIEW_STAGES:
            raise ValueError("Invalid API review stage")
        self.stage = stage
        self.j = job
        self.options = api_settings(job.cfg, require_key=True)
        self.provider = {k: self.options[k] for k in ("model", "endpoint")}
        self.identity = _digest(json.dumps(["vision-chat-v1", self.provider], sort_keys=True).encode())

    def ask_many(self, requests):
        return [self.ask(*args) for args in requests]

    def ask(self, image, prompt, kind, target):
        from .full_delivery import save
        from .visual_review_queue import persist
        if kind not in ("object", "event"):
            raise ValueError("Invalid vision task")
        stream = io.BytesIO()
        image.convert("RGB").save(stream, "JPEG", quality=95)
        jpeg = stream.getvalue()
        stage = self.stage or ("event_review" if kind == "event" else "object_review")
        meta = dict(stage=stage, kind=kind, target=str(target), prompt=prompt, model_sha=self.identity,
                    image_sha=_digest(jpeg), provider=self.provider)
        name = _digest(json.dumps(meta, sort_keys=True).encode())
        folder = self.j.out / "visual_evidence" / kind
        folder.mkdir(parents=True, exist_ok=True)
        path, cached = folder / (name + ".jpg"), folder / (name + ".json")
        if cached.exists():
            record = json.loads(cached.read_text(encoding="utf-8"))
            if (any(record.get(k) != v for k, v in meta.items()) or not path.is_file()
                    or _digest(path.read_bytes()) != meta["image_sha"]
                    or _parse(record["raw_response"], kind, prompt) != record.get("answer")):
                raise ValueError("Mismatched API evidence")
        else:
            path.write_bytes(jpeg)
            content = [{"type": "text", "text": prompt},
                       {"type": "image_url", "image_url": {
                           "url": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")}}]
            raw = _send(self.options, dict(model=self.options["model"], temperature=0,
                        messages=[dict(role="user", content=content)]))
            answer = _parse(raw, kind, prompt)
            record = dict(meta, answer=answer, raw_response=raw, at=time.time())
            save(cached, record)
        persist(self, kind, target, record)
        return record["answer"].copy()
