"""Offline test-data resolution for disconnected (air-gapped) EvalHub jobs.

EvalHub stages the job's ``test_data_ref`` bundle read-only under ``/test_data``.
Garak scans that resolve detector models through the Hugging Face hub
(``garak-llm/roberta_toxicity_classifier``,
``garak-llm/refutation_detector_distilbert``) or load the tiktoken
``cl100k_base`` encoding otherwise call huggingface.co and
openaipublic.blob.core.windows.net. On a disconnected cluster those requests
fail and huggingface_hub's retries consume the whole ``timeout_seconds``
budget until the scan times out (RHAI-137667).

This module detects a staged offline bundle under ``/test_data`` and returns
the environment variables that keep the scan fully offline:

* A staged Hugging Face hub cache (``models--*`` entries under
  ``/test_data/hub``, or at the bundle root for bundles built with the
  pre-``copy_cache_glob`` tooling) maps to ``HF_HUB_CACHE`` and pins
  ``HF_HUB_OFFLINE``/``TRANSFORMERS_OFFLINE`` so huggingface_hub and
  transformers resolve detector models from the staged cache without any
  network attempt (missing entries fail immediately with a clear error
  instead of exhausting retries).
* A staged tiktoken cache (``/test_data/tiktoken``) maps to
  ``TIKTOKEN_CACHE_DIR`` so probes such as
  ``garak.probes.divergence.RepeatedToken`` read ``cl100k_base`` from the
  bundle instead of downloading it from openaipublic.
* An explicit ``hf_cache_path`` job parameter (the pre-existing escape hatch)
  keeps working and takes precedence over auto-detection.

Connected jobs without a staged bundle are unaffected: no variables are set
and the libraries keep their default online behavior.
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

TEST_DATA_DIR = Path("/test_data")
_HUB_CACHE_SUBDIR = "hub"
_TIKTOKEN_CACHE_SUBDIR = "tiktoken"
# The tiktoken encoding garak's divergence probes load. tiktoken stores cache
# entries under the SHA-1 hex digest of the blob's download URL, not of the
# encoding name.
_GARAK_TIKTOKEN_ENCODING = "cl100k_base"
_GARAK_TIKTOKEN_BLOB_URL = "https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken"


def _find_staged_hf_cache(test_data_root: Path) -> Path | None:
    """Locate a staged Hugging Face hub cache inside the test-data bundle.

    The bundle tooling stages HF cache entries under ``<root>/hub``; bundles
    built with earlier tooling place ``models--*`` directly at the bundle
    root. Both layouts must resolve so the adapter works with either bundle
    (RHAI-137667: adapter and bundle layout must use the same path).
    """
    for candidate in (test_data_root / _HUB_CACHE_SUBDIR, test_data_root):
        try:
            if candidate.is_dir() and any(candidate.glob("models--*")):
                return candidate
        except OSError:  # unreadable mount entry — treat as not staged
            continue
    return None


def _find_staged_tiktoken_cache(test_data_root: Path) -> Path | None:
    """Locate a non-empty staged tiktoken cache under the test-data bundle."""
    candidate = test_data_root / _TIKTOKEN_CACHE_SUBDIR
    try:
        if candidate.is_dir() and any(candidate.iterdir()):
            return candidate
    except OSError:
        return None
    return None


def _warn_on_missing_garak_encoding(tiktoken_cache_dir: Path) -> None:
    """Log an actionable warning when cl100k_base is absent from the staged cache.

    A missing entry does not fail the job: garak only loads the encoding for
    some probes, and connected clusters can still download it. On a
    disconnected cluster the scan would previously burn its whole timeout on
    the download attempt, so surfacing the staging gap early in the logs is
    the fastest way to diagnose it.
    """
    expected_entry = hashlib.sha1(_GARAK_TIKTOKEN_BLOB_URL.encode()).hexdigest()
    if (tiktoken_cache_dir / expected_entry).is_file():
        logger.info(
            "Staged tiktoken cache at %s contains the %s entry",
            tiktoken_cache_dir,
            _GARAK_TIKTOKEN_ENCODING,
        )
        return
    logger.warning(
        "Staged tiktoken cache %s has no %s entry (expected file %s). Garak "
        "probes that need this encoding will fall back to downloading it, "
        "which fails on disconnected clusters. Re-stage the bundle with a "
        "cache populated by tiktoken.get_encoding(%r).",
        tiktoken_cache_dir,
        _GARAK_TIKTOKEN_ENCODING,
        expected_entry,
        _GARAK_TIKTOKEN_ENCODING,
    )


def resolve_offline_env(
    hf_cache_path: str = "",
    *,
    test_data_root: Path | str | None = None,
) -> dict[str, str]:
    """Return env vars that keep a garak scan offline when data is staged.

    Args:
        hf_cache_path: Explicit ``parameters.hf_cache_path`` job parameter.
            When set it is used as ``HF_HUB_CACHE`` and takes precedence over
            auto-detection; offline vars are pinned because a staged cache
            means the scan must not reach huggingface.co.
        test_data_root: Test-data mount root. Defaults to :data:`TEST_DATA_DIR`
            and is overridable for tests.

    Returns:
        Env var dict suitable for ``run_garak_scan(env=...)``. Empty when no
        offline data is staged or configured, which preserves the default
        online behavior for connected jobs.
    """
    root = Path(test_data_root) if test_data_root is not None else TEST_DATA_DIR

    env: dict[str, str] = {}

    if hf_cache_path:
        env["HF_HUB_CACHE"] = hf_cache_path
    else:
        staged_hf_cache = _find_staged_hf_cache(root)
        if staged_hf_cache is not None:
            env["HF_HUB_CACHE"] = str(staged_hf_cache)

    if "HF_HUB_CACHE" in env:
        # Offline mode makes huggingface_hub resolve models from the staged
        # cache without HEAD requests, and makes a missing entry fail fast
        # with a clear error instead of exhausting retries on a blocked
        # network until the scan times out.
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
        logger.info("HF offline mode: HF_HUB_CACHE=%s, Hub downloads disabled", env["HF_HUB_CACHE"])

    tiktoken_cache = _find_staged_tiktoken_cache(root)
    if tiktoken_cache is not None:
        env["TIKTOKEN_CACHE_DIR"] = str(tiktoken_cache)
        logger.info("Using staged tiktoken cache: %s", tiktoken_cache)
        _warn_on_missing_garak_encoding(tiktoken_cache)

    return env
