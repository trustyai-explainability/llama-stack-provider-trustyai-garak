"""Tests for offline test-data resolution (RHAI-137667)."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

import pytest

from llama_stack_provider_trustyai_garak.evalhub import offline_data
from llama_stack_provider_trustyai_garak.evalhub.offline_data import resolve_offline_env

_CL100K_ENTRY = hashlib.sha1(b"https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken").hexdigest()


def _stage_hf_cache(root: Path, *, under_hub: bool = True) -> Path:
    cache_root = root / "hub" if under_hub else root
    model_dir = cache_root / "models--garak-llm--roberta_toxicity_classifier"
    model_dir.mkdir(parents=True)
    (model_dir / "refs").mkdir()
    (model_dir / "refs" / "main").write_text("abc123", encoding="utf-8")
    return cache_root


def _stage_tiktoken_cache(root: Path, *, with_cl100k: bool = True) -> Path:
    cache_dir = root / "tiktoken"
    cache_dir.mkdir(parents=True)
    if with_cl100k:
        (cache_dir / _CL100K_ENTRY).write_bytes(b"\x00" * 16)
    else:
        (cache_dir / "some-other-encoding-entry").write_bytes(b"\x00" * 16)
    return cache_dir


def test_missing_test_data_root_returns_empty_env(tmp_path):
    """No /test_data mount → no env vars, default online behavior is preserved."""
    assert resolve_offline_env(test_data_root=tmp_path / "does-not-exist") == {}


def test_empty_test_data_root_returns_empty_env(tmp_path):
    assert resolve_offline_env(test_data_root=tmp_path) == {}


def test_staged_bundle_sets_full_offline_env(tmp_path):
    """hub/ layout (pipeline tooling after the copy_cache_glob fix) → all four vars."""
    _stage_hf_cache(tmp_path, under_hub=True)
    _stage_tiktoken_cache(tmp_path)

    env = resolve_offline_env(test_data_root=tmp_path)

    assert env == {
        "HF_HUB_CACHE": str(tmp_path / "hub"),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "TIKTOKEN_CACHE_DIR": str(tmp_path / "tiktoken"),
    }


def test_legacy_root_layout_resolves_bundle_root(tmp_path):
    """models--* at the bundle root (pre-copy_cache_glob bundles) still cache-hit."""
    _stage_hf_cache(tmp_path, under_hub=False)
    _stage_tiktoken_cache(tmp_path)

    env = resolve_offline_env(test_data_root=tmp_path)

    assert env["HF_HUB_CACHE"] == str(tmp_path)
    assert env["HF_HUB_OFFLINE"] == "1"
    assert env["TIKTOKEN_CACHE_DIR"] == str(tmp_path / "tiktoken")


def test_hub_subdir_preferred_over_bundle_root(tmp_path, caplog):
    """Without a scratch dir the caches cannot be merged: hub/ wins with a warning."""
    _stage_hf_cache(tmp_path, under_hub=True)
    _stage_hf_cache(tmp_path, under_hub=False)

    with caplog.at_level(logging.WARNING, logger=offline_data.__name__):
        env = resolve_offline_env(test_data_root=tmp_path)

    assert env["HF_HUB_CACHE"] == str(tmp_path / "hub")
    assert any("multiple locations" in record.message for record in caplog.records)


def test_mixed_layouts_merge_into_symlink_cache(tmp_path):
    """Models staged under both hub/ and the root all resolve from one cache.

    /test_data is read-only, so the merged cache is a tree of symlinks in the
    scan's scratch dir. Both models must be visible through it (Sourcery:
    mixed cache layouts must not silently exclude a staged model).
    """
    _stage_hf_cache(tmp_path, under_hub=True)
    root_only = tmp_path / "models--garak-llm--refutation_detector_distilbert"
    (root_only / "refs").mkdir(parents=True)
    (root_only / "refs" / "main").write_text("abc123", encoding="utf-8")
    scratch = tmp_path / "scratch"
    scratch.mkdir()

    env = resolve_offline_env(test_data_root=tmp_path, scratch_dir=scratch)

    merged = Path(env["HF_HUB_CACHE"])
    assert merged == scratch / "merged-hf-cache"
    assert merged.is_dir()
    staged = {entry.name for entry in merged.iterdir()}
    assert staged == {
        "models--garak-llm--roberta_toxicity_classifier",
        "models--garak-llm--refutation_detector_distilbert",
    }
    # The symlinks point back at the read-only bundle entries.
    assert (merged / "models--garak-llm--refutation_detector_distilbert" / "refs" / "main").is_file()
    assert env["HF_HUB_OFFLINE"] == "1"


def test_unreadable_mount_logs_warning(monkeypatch, tmp_path, caplog):
    """OSError while inspecting /test_data is surfaced, not treated as absent data."""
    real_is_dir = Path.is_dir

    def flaky_is_dir(self):
        if self == tmp_path:
            raise OSError("permission denied")
        return real_is_dir(self)

    monkeypatch.setattr(Path, "is_dir", flaky_is_dir)

    with caplog.at_level(logging.WARNING, logger=offline_data.__name__):
        env = resolve_offline_env(test_data_root=tmp_path)

    assert env == {}
    assert any("permission denied" in record.message for record in caplog.records)


def test_require_garak_encoding_missing_entry_raises(tmp_path):
    """A divergence scan with an incomplete staged tiktoken cache fails fast."""
    _stage_hf_cache(tmp_path)
    _stage_tiktoken_cache(tmp_path, with_cl100k=False)

    from llama_stack_provider_trustyai_garak.evalhub.offline_data import OfflineStagingError

    with pytest.raises(OfflineStagingError, match="cl100k_base"):
        resolve_offline_env(test_data_root=tmp_path, require_garak_encoding=True)


def test_require_garak_encoding_present_entry_does_not_raise(tmp_path):
    _stage_hf_cache(tmp_path)
    _stage_tiktoken_cache(tmp_path, with_cl100k=True)

    env = resolve_offline_env(test_data_root=tmp_path, require_garak_encoding=True)

    assert env["TIKTOKEN_CACHE_DIR"] == str(tmp_path / "tiktoken")


def test_tiktoken_only_does_not_set_hf_vars(tmp_path):
    """A bundle with only a tiktoken cache must not force HF offline mode."""
    _stage_tiktoken_cache(tmp_path)

    env = resolve_offline_env(test_data_root=tmp_path)

    assert env == {"TIKTOKEN_CACHE_DIR": str(tmp_path / "tiktoken")}


def test_empty_tiktoken_dir_is_ignored(tmp_path):
    (tmp_path / "tiktoken").mkdir()

    assert resolve_offline_env(test_data_root=tmp_path) == {}


def test_explicit_hf_cache_path_wins_over_auto_detection(tmp_path):
    """parameters.hf_cache_path keeps precedence and pins offline mode."""
    _stage_hf_cache(tmp_path, under_hub=True)

    env = resolve_offline_env(hf_cache_path="/custom/hf-cache", test_data_root=tmp_path)

    assert env["HF_HUB_CACHE"] == "/custom/hf-cache"
    assert env["HF_HUB_OFFLINE"] == "1"
    assert env["TRANSFORMERS_OFFLINE"] == "1"


def test_missing_cl100k_entry_logs_warning(tmp_path, caplog):
    """A staged tiktoken cache without cl100k_base is surfaced early in the logs."""
    _stage_tiktoken_cache(tmp_path, with_cl100k=False)

    with caplog.at_level(logging.WARNING, logger=offline_data.__name__):
        env = resolve_offline_env(test_data_root=tmp_path)

    assert env["TIKTOKEN_CACHE_DIR"] == str(tmp_path / "tiktoken")
    assert any("cl100k_base" in record.message for record in caplog.records)


def test_present_cl100k_entry_does_not_warn(tmp_path, caplog):
    _stage_hf_cache(tmp_path)
    _stage_tiktoken_cache(tmp_path, with_cl100k=True)

    with caplog.at_level(logging.WARNING, logger=offline_data.__name__):
        resolve_offline_env(test_data_root=tmp_path)

    assert not [record for record in caplog.records if record.levelno >= logging.WARNING]


def test_module_default_test_data_dir_is_test_data():
    assert offline_data.TEST_DATA_DIR == Path("/test_data")


def test_garak_tiktoken_entry_matches_real_tiktoken_cache_name():
    """The cl100k_base entry name must equal tiktoken's on-disk cache file.

    tiktoken stores entries under the SHA-1 of the blob's download URL. The
    RHAI-137667 bundle ships ``tiktoken/9b5ad71b2ce5302211f9c61530b329a4922fc6a4``;
    this pins the constant against that real-world filename so a change in
    either tiktoken's layout or this module cannot silently diverge.
    """
    expected = hashlib.sha1(offline_data._GARAK_TIKTOKEN_BLOB_URL.encode()).hexdigest()
    assert expected == "9b5ad71b2ce5302211f9c61530b329a4922fc6a4"
