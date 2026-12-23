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
* Bundles that stage HF cache entries in *both* locations (under ``hub/`` and
  at the root) are merged into a single symlinked cache tree inside the scan's
  scratch directory, so every staged model is visible to offline mode.
* When the scan's probe selection explicitly targets garak's ``divergence``
  probes (the only garak probes that load tiktoken), a staged tiktoken cache
  that lacks the ``cl100k_base`` entry fails the job immediately with a
  staging error instead of letting tiktoken attempt a download that cannot
  succeed on a disconnected cluster. Tag-based selections cannot be resolved
  statically, so they keep the warning.
* Access errors while inspecting the ``/test_data`` mount are logged instead
  of being silently treated as absent data.

Connected jobs without a staged bundle are unaffected: no variables are set
and the libraries keep their default online behavior.
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

from ..errors import GarakError

logger = logging.getLogger(__name__)


class OfflineStagingError(GarakError):
    """The staged offline bundle cannot support the requested scan."""


TEST_DATA_DIR = Path("/test_data")
_HUB_CACHE_SUBDIR = "hub"
_TIKTOKEN_CACHE_SUBDIR = "tiktoken"
# The tiktoken encoding garak's divergence probes load. tiktoken stores cache
# entries under the SHA-1 hex digest of the blob's download URL, not of the
# encoding name.
_GARAK_TIKTOKEN_ENCODING = "cl100k_base"
_GARAK_TIKTOKEN_BLOB_URL = "https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken"


def _staged_hf_cache_candidates(test_data_root: Path) -> list[Path]:
    """Return every bundle location that holds staged HF hub cache entries.

    The bundle tooling stages HF cache entries under ``<root>/hub``; bundles
    built with earlier tooling place ``models--*`` directly at the bundle
    root. Both layouts must resolve so the adapter works with either bundle
    (RHAI-137667: adapter and bundle layout must use the same path). A bundle
    that stages entries in both locations returns both candidates so callers
    can merge them.
    """
    candidates: list[Path] = []
    for candidate in (test_data_root / _HUB_CACHE_SUBDIR, test_data_root):
        try:
            if candidate.is_dir() and any(candidate.glob("models--*")):
                candidates.append(candidate)
        except OSError as exc:
            # An unreadable mount entry is a staging problem, not an absent
            # bundle: without these vars a disconnected scan silently falls
            # back to doomed remote downloads (RHAI-137667).
            logger.warning("Unable to inspect %s for a staged HF cache: %s", candidate, exc)
    return candidates


def _merge_hf_cache_candidates(candidates: list[Path], scratch_dir: Path) -> Path:
    """Merge staged HF caches from several bundle locations into one cache tree.

    ``/test_data`` is mounted read-only, so the merged cache is a tree of
    symlinks under the scan's writable scratch directory. huggingface_hub
    resolves cache entries through symlinks, so no copy of the (potentially
    multi-GB) models is needed. The first staged entry wins on name clashes,
    which cannot happen between layouts built by the same tooling.
    """
    merged = scratch_dir / "merged-hf-cache"
    merged.mkdir(parents=True, exist_ok=True)
    for candidate in candidates:
        for entry in sorted(candidate.glob("models--*")):
            target = merged / entry.name
            if target.exists() or target.is_symlink():
                continue
            target.symlink_to(entry)
    logger.info(
        "Merged staged HF caches from %s into %s",
        [str(candidate) for candidate in candidates],
        merged,
    )
    return merged


def _find_staged_tiktoken_cache(test_data_root: Path) -> Path | None:
    """Locate a non-empty staged tiktoken cache under the test-data bundle."""
    candidate = test_data_root / _TIKTOKEN_CACHE_SUBDIR
    try:
        if candidate.is_dir() and any(candidate.iterdir()):
            return candidate
    except OSError as exc:
        logger.warning("Unable to inspect %s for a staged tiktoken cache: %s", candidate, exc)
        return None
    return None


def _validate_staged_garak_encoding(tiktoken_cache_dir: Path, *, required: bool) -> None:
    """Validate that the staged tiktoken cache carries garak's ``cl100k_base``.

    tiktoken stores cache entries under the SHA-1 hex digest of the blob's
    download URL, not of the encoding name. A missing entry only fails the
    job when the scan is known to load the encoding (``required``): garak's
    ``divergence`` probes would otherwise make a download attempt that cannot
    succeed on a disconnected cluster and burns scan time. When the need
    cannot be established statically (tag-based probe selections, connected
    clusters that can still download) an actionable warning is logged
    instead.
    """
    expected_entry = hashlib.sha1(_GARAK_TIKTOKEN_BLOB_URL.encode()).hexdigest()
    if (tiktoken_cache_dir / expected_entry).is_file():
        logger.info(
            "Staged tiktoken cache at %s contains the %s entry",
            tiktoken_cache_dir,
            _GARAK_TIKTOKEN_ENCODING,
        )
        return
    if required:
        raise OfflineStagingError(
            "The staged tiktoken cache %s has no %s entry (expected file %s), "
            "but this scan selects probes that load it. Re-stage the bundle "
            "with a cache populated by tiktoken.get_encoding(%r).",
            tiktoken_cache_dir,
            _GARAK_TIKTOKEN_ENCODING,
            expected_entry,
            _GARAK_TIKTOKEN_ENCODING,
        )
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
    scratch_dir: Path | str | None = None,
    require_garak_encoding: bool = False,
) -> dict[str, str]:
    """Return env vars that keep a garak scan offline when data is staged.

    Args:
        hf_cache_path: Explicit ``parameters.hf_cache_path`` job parameter.
            When set it is used as ``HF_HUB_CACHE`` and takes precedence over
            auto-detection; offline vars are pinned because a staged cache
            means the scan must not reach huggingface.co.
        test_data_root: Test-data mount root. Defaults to :data:`TEST_DATA_DIR`
            and is overridable for tests.
        scratch_dir: Writable scratch directory (the scan's working dir).
            Used to merge a bundle that stages HF cache entries in several
            locations into one symlinked cache tree.
        require_garak_encoding: Fail with :class:`OfflineStagingError` when
            the staged tiktoken cache lacks the ``cl100k_base`` entry. Pass
            this only when the scan is known to load it (garak ``divergence``
            probes): it saves a doomed download attempt on disconnected
            clusters, but would false-fail connected jobs that can download.

    Returns:
        Env var dict suitable for ``run_garak_scan(env=...)``. Empty when no
        offline data is staged or configured, which preserves the default
        online behavior for connected jobs.

    Raises:
        OfflineStagingError: ``require_garak_encoding`` is set and the staged
            tiktoken cache cannot satisfy it.
    """
    root = Path(test_data_root) if test_data_root is not None else TEST_DATA_DIR

    env: dict[str, str] = {}

    if hf_cache_path:
        env["HF_HUB_CACHE"] = hf_cache_path
    else:
        candidates = _staged_hf_cache_candidates(root)
        staged_hf_cache: Path | None = None
        if len(candidates) == 1:
            staged_hf_cache = candidates[0]
        elif candidates:
            if scratch_dir is not None:
                try:
                    staged_hf_cache = _merge_hf_cache_candidates(candidates, Path(scratch_dir))
                except OSError as exc:
                    logger.warning(
                        "Unable to merge staged HF caches %s into %s: %s; using %s",
                        [str(candidate) for candidate in candidates],
                        scratch_dir,
                        exc,
                        candidates[0],
                    )
                    staged_hf_cache = candidates[0]
            else:
                # Without a writable scratch dir the caches cannot be merged:
                # prefer hub/ and warn, because a model staged only in the
                # other location will fail the scan with a clear offline error.
                logger.warning(
                    "Bundle stages HF cache entries in multiple locations %s; "
                    "using %s. Models staged only in the other location will "
                    "not resolve in offline mode.",
                    [str(candidate) for candidate in candidates],
                    candidates[0],
                )
                staged_hf_cache = candidates[0]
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
        _validate_staged_garak_encoding(tiktoken_cache, required=require_garak_encoding)

    return env
