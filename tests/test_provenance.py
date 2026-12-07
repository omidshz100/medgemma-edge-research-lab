"""Regression tests for the provenance review; no model download required."""
from pathlib import Path

from inference import catalog


def test_pending_config_cannot_rename_a_running_model(monkeypatch, tmp_path):
    entry = {
        "key": "one",
        "model_id": "one",
        "quantization": "Q4_K_M",
        "gguf_filename": "one.gguf",
        "expected_bytes": 4,
    }
    folder = tmp_path / "models"
    folder.mkdir()
    model = folder / "one.gguf"
    model.write_bytes(b"test")
    monkeypatch.setattr(catalog, "ROOT", tmp_path)
    monkeypatch.setattr(catalog, "catalog", lambda: [entry])
    profile = {"model_path": model.resolve(), "context_size": 4096,
               "host": "127.0.0.1", "port": 8080}
    cfg = {"model_path": "models/one.gguf", "model_id": "one",
           "quantization": "Q4_K_M", "context_size": 4096,
           "host": "127.0.0.1", "port": 8080}
    monkeypatch.setattr(catalog, "running_profile", lambda: profile)
    monkeypatch.setattr(catalog, "inference_config", lambda: cfg)
    assert catalog.loaded_entry() == entry
    cfg["context_size"] = 8192
    assert catalog.loaded_entry() is None
    cfg["context_size"] = 4096
    cfg["model_path"] = "models/two.gguf"
    assert catalog.loaded_entry() is None
    cfg["model_path"] = "models/one.gguf"
    cfg["model_id"] = "two"
    assert catalog.loaded_entry() is None


def test_running_profile_rejects_missing_process(monkeypatch, tmp_path):
    monkeypatch.setattr(catalog, "PID_PATH", tmp_path / "missing.pid")
    assert catalog.running_profile() is None


def test_locked_experiment_rejects_same_model_different_context_or_digest():
    identity = {"model_id": "one", "quantization": "Q4_K_M",
                "context_size": 4096, "gguf_filename": "one.gguf",
                "model_sha256": "abc", "engine_version": "v1"}
    assert catalog.generation_allowed(identity, identity)[0]
    for key, value in (("context_size", 8192), ("model_sha256", "def"),
                       ("engine_version", "v2"), ("gguf_filename", "two.gguf")):
        assert not catalog.generation_allowed(identity, dict(identity, **{key: value}))[0]
