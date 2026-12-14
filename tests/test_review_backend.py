"""No external requests. Exercise real rasters, persistence and the production CLI."""
import base64
import json
import sys
from urllib.error import HTTPError

import pytest

from test_full_delivery import fixture_job
from urban_monitor import production
from urban_monitor.submeter import full_orchestrator as runner
from urban_monitor.submeter import review_backend as api
from urban_monitor.submeter.full_delivery import preflight, supplement, objects, events, export, audit
from urban_monitor.submeter.visual_review import run_review


def settings():
    return dict(endpoint="https://example.invalid/v1/chat/completions", model="test-vision")


def verdict(state=None):
    fields = dict(state=state) if state else dict(candidate_class="roof_only", roof_coverage="complete")
    return json.dumps(dict(confidence=.93, reason="Visible adjacent roof edges", **fields))


@pytest.fixture
def job(tmp_path, monkeypatch):
    monkeypatch.setenv(api.KEY, "test-secret-value")
    j = fixture_job(tmp_path)
    j.cfg.update(review_mode="api", review_api=settings())
    yield j
    j.close()


def test_cloud_interface_through_export(job, monkeypatch):
    calls = []

    def provider(opts, payload):
        text, image = payload["messages"][0]["content"]
        jpg = base64.b64decode(image["image_url"]["url"].split(",")[1])
        assert jpg in [p.read_bytes() for p in (job.out/"visual_evidence").rglob("*.jpg")]
        calls.append(text["text"])
        if "Compared periods" in text["text"]:
            return verdict("demolition" if "18 then 19" in text["text"] else "addition")
        return verdict()

    monkeypatch.setattr(api, "_send", provider)
    preflight(job)
    supplement(job)
    objects(job)
    run_review(job, "object_review")
    run_review(job, "geometry_review")
    n = len(calls)
    assert n > 0
    job.db.execute("UPDATE objects SET reviewed=0")
    job.db.execute("DELETE FROM reviews")
    job.db.commit()
    run_review(job, "object_review")
    assert len(calls) == n
    assert job.db.execute("SELECT count(*) FROM reviews").fetchone()[0] == n
    # Alignment is a separate GPU stage, explicitly stubbed in this fixture.
    job.db.execute("UPDATE objects SET aligned=1")
    job.db.commit()
    events(job)
    run_review(job, "event_review")
    assert len(calls) > n
    export(job)
    audit(job)
    receipt = json.loads((job.out/"DELIVERY.json").read_text(encoding="utf8"))
    assert receipt["review_mode"] == "API_VISION" and receipt["review_count"] == len(calls)
    assert receipt['review_records_by_stage'] == dict(object_review=n, geometry_review=0, event_review=len(calls)-n)
    assert receipt["unknown_business_states"] == 0
    for path in job.out.rglob("*.json"):
        assert b"test-secret-value" not in path.read_bytes()


def test_recheck_before_api_exclusion(job, monkeypatch):
    calls = []
    def provider(opts, payload):
        calls.append(payload)
        return verdict() if len(calls) > 1 else verdict().replace("roof_only","nonbuilding")
    monkeypatch.setattr(api, "_send", provider)
    preflight(job)
    supplement(job)
    objects(job)
    run_review(job, "object_review")
    assert "Other periods" in calls[1]["messages"][0]["content"][0]["text"]
    assert job.db.execute("SELECT count(*) FROM objects WHERE retained=0").fetchone()[0] == 0


def test_bad_response_never_becomes_state(job, monkeypatch):
    preflight(job)
    supplement(job)
    objects(job)
    monkeypatch.setattr(api, "_send", lambda *_: '{"state":"unknown"}')
    with pytest.raises(RuntimeError, match="verdict"):
        run_review(job, "object_review")
    assert job.db.execute("SELECT count(*) FROM reviews").fetchone()[0] == 0
    assert job.db.execute("SELECT count(*) FROM objects WHERE reviewed=1").fetchone()[0] == 0


@pytest.mark.parametrize("opts", [dict(api_key="inline"), dict(endpoint="http://example.org/chat/completions"),
                                  dict(endpoint="https://user:pass@example.org/chat/completions"),
                                  dict(model=""), dict(retries=10)])
def test_config_validation(opts):
    with pytest.raises(ValueError):
        api.api_settings(dict(review_api={**settings(), **opts}))


def test_no_retry_on_billing_error(job, monkeypatch):
    calls = []
    class Billing:
        def open(self, request, timeout):
            calls.append(timeout)
            raise HTTPError(request.full_url, 402, "balance", {}, None)
    monkeypatch.setattr(api, "build_opener", lambda *_: Billing())
    with pytest.raises(RuntimeError, match="402"):
        api._send(api.api_settings(job.cfg), {})
    assert calls == [60]


@pytest.mark.parametrize("mode", ["api", "deterministic"])
def test_plan_and_runner_without_local_weights(mode, job, monkeypatch, capsys):
    cfg = dict(job.cfg, review_mode=mode, compute_python=sys.executable, source_root=str(job.root))
    job.path.write_text(json.dumps(cfg), encoding="utf-8-sig")
    production.main(["full-plan", "--manifest", str(job.path)])
    plan = json.loads(capsys.readouterr().out)
    assert plan["local_visual_weights_required"] is False
    assert plan["visual_review_required"] == (mode == "api")
    assert "test-secret-value" not in json.dumps(plan)
    def stop(cmd, **kwargs):
        assert cmd[-1] == "preflight" and api.KEY not in kwargs["env"]
        with pytest.raises(OSError):
            runner.run(job.path)
        raise RuntimeError("preflight reached")
    monkeypatch.setattr(runner.subprocess, "Popen", stop)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="preflight reached"):
            runner.run(job.path)


def test_bad_mode_and_missing_credentials_fail_before_run(job, monkeypatch):
    with pytest.raises(ValueError):
        api.review_mode(dict(review_mode="bogus"))
    monkeypatch.delenv(api.KEY)
    job.path.write_text(json.dumps(job.cfg), encoding="utf8")
    with pytest.raises(ValueError, match=api.KEY):
        runner.run(job.path)
    assert not (job.out/"PIPELINE.json").exists()

def test_transport_builds_single_authenticated_call(job, monkeypatch):
    import io
    calls = []
    class Stub:
        def open(self, request, timeout):
            calls.append(json.loads(request.data))
            assert request.get_header("Authorization") == "Bearer test-secret-value"
            assert request.full_url == settings()["endpoint"]
            msg = {"choices": [{"message": {"content": verdict("stable")}}]}
            return io.BytesIO(json.dumps(msg).encode())

    monkeypatch.setattr(api, "build_opener", lambda *_: Stub())
    from PIL import Image
    im = Image.new("RGB", (32,32), "white")
    reviewer = api.ApiReviewer(job)
    assert reviewer.ask(im, "test", "event", 99)["state"] == "stable"
    assert api.ApiReviewer(job).ask(im, "test", "event", 99)["state"] == "stable"
    assert len(calls) == 1
    assert "test-secret-value" not in json.dumps(calls)
    assert calls[0]["model"] == "test-vision"
    path = next((job.out / "visual_evidence").rglob("*.jpg"))
    path.write_bytes(b"altered")
    with pytest.raises(ValueError, match="Mismatched"):
        reviewer.ask(im, "test", "event", 99)
    assert len(calls) == 1


def test_production_defaults_and_frozen_provider(monkeypatch, capsys):
    monkeypatch.setenv(api.ENDPOINT, settings()['endpoint'])
    monkeypatch.setenv(api.MODEL, settings()['model'])
    monkeypatch.delenv(api.KEY, raising=False)
    inputs = {}
    bound = api.bind_review(inputs)
    assert inputs == {}
    assert api.review_mode(bound) == "api"
    assert bound["facade_residual_cleanup"] == "audit"
    assert api.KEY not in bound and "api_key" not in bound["review_api"]
    monkeypatch.setenv(api.MODEL, "unselected-model")
    assert api.api_settings(bound)["model"] == settings()["model"]
    production.main(["status"])
    defaults = json.loads(capsys.readouterr().out)["full_area_defaults"]
    assert defaults["review_mode"] == "api"
    assert defaults["review_stages"] == ["object_review", "geometry_review", "event_review"]


def test_missing_provider_never_falls_back(monkeypatch):
    monkeypatch.delenv(api.ENDPOINT, raising=False)
    monkeypatch.delenv(api.MODEL, raising=False)
    with pytest.raises(ValueError, match=api.ENDPOINT):
        api.bind_review({})
    with pytest.raises(ValueError, match="credentials"):
        api.bind_review(dict(review_api=settings(), api_key="invalid"))
    assert api.bind_review(dict(review_api=settings()))["review_mode"] == "api"
    assert api.review_mode(dict(visual_receipt="old")) == "local"
    assert api.review_mode(dict(source_sha256={"old": "digest"})) == "local"
    assert api.bind_review(dict(review_mode="deterministic")) == {"review_mode": "deterministic"}
    cfg = dict(review_mode="local", review_python="python", visual_receipt="old", visual_model="model")
    assert api.bind_review(cfg) == cfg


def test_default_api_records_each_stage_and_recovers_missing_epoch(job, monkeypatch):
    job.cfg.pop("review_mode")
    job.cfg = api.bind_review(job.cfg)
    replies = []
    def reply(opts, payload):
        prompt = payload["messages"][0]["content"][0]["text"]
        replies.append(prompt)
        if "Compared periods" in prompt:
            return verdict("stable")
        return verdict().replace("roof_only", "roof_and_facade") if len(replies)==1 else verdict()
    monkeypatch.setattr(api, "_send", reply)
    preflight(job)
    supplement(job)
    objects(job)
    run_review(job, "object_review")
    # Simulate one repaired shape without loading a GPU in the API suite.
    job.db.execute("CREATE TABLE geometry_proposals(uid INTEGER,variant TEXT,geom BLOB,meta TEXT)")
    job.db.execute("""INSERT INTO geometry_proposals SELECT uid,'fixture',clean,'{}' FROM objects
                      WHERE json_extract(meta,'$.geometry_repair_required')=1""")
    run_review(job, "geometry_review")
    job.db.execute("UPDATE objects SET aligned=1")
    job.db.commit()
    events(job)
    run_review(job,"event_review")
    counts = dict(job.db.execute("SELECT json_extract(response,'$.stage'),count(*) FROM reviews GROUP BY 1"))
    assert counts == dict(object_review=5, geometry_review=1, event_review=4)
    assert job.db.execute("SELECT count(*) FROM recovery WHERE status='PENDING' AND epoch='19'").fetchone()[0] == 2
    with pytest.raises(ValueError,match="contradictions"):
        audit(job)
    assert not (job.out/"DELIVERY.json").exists()
