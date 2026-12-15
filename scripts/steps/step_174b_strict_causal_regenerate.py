#!/usr/bin/env python3
"""Re-run the Step 174 sealed-envelope suite with strictly causal features.

This entry point deliberately delegates all training, scoring, embargo,
lambda-grid, and falsification logic to the audited Step 174 implementation.
It differs only in pinning strict-causal features, isolating cache paths when
requested, and refusing to write an artifact unless the clean-origin arms ran.

The pinned historical raw-window corpus is required; cached JSON results are
not sufficient to regenerate per-epoch Gram matrices.
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
ENV_PATH = REPO_ROOT / ".env.local"
ENGINE_PATH = Path(__file__).with_name("step_174_sealed_envelope_prediction.py")
DEFAULT_RESULTS_DIR = REPO_ROOT / "data" / "ppp_live" / "results"
DEFAULT_OUT_PATH = (
    REPO_ROOT
    / "results"
    / "outputs"
    / "step_174b_strict_causal_regeneration.json"
)
EXPECTED_PRODUCTION_SCHEMA = (
    "nochan_sm_e_r3c_f2pdev60-dev120-dl2xrmp_fcb_wv_sid_strict"
)


def _load_env_file() -> None:
    if not ENV_PATH.exists():
        return
    for line in ENV_PATH.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(
                key.strip(), value.strip().strip('"').strip("'")
            )


def _load_engine():
    sys.path.insert(0, str(REPO_ROOT))
    spec = importlib.util.spec_from_file_location(
        "tep_step_174_engine", ENGINE_PATH
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load Step 174 engine from {ENGINE_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _selected_corpus(results_dir: Path) -> list[Path]:
    corpus_end = int(float(os.environ.get(
        "TEP_STEP174_CORPUS_END_WID", "1793132392"
    )))
    corpus_n = int(float(os.environ.get("TEP_STEP174_CORPUS_N", "40")))
    paths = sorted(results_dir.glob("raw_window_*.pkl"), key=lambda p: p.name)
    paths = [p for p in paths if _window_id(p) <= corpus_end]
    return paths[-corpus_n:]


def _window_id(path: Path) -> int:
    stem = path.stem
    for prefix in ("last_result_window_", "raw_window_"):
        if stem.startswith(prefix):
            return int(stem[len(prefix):])
    return int(stem.split("_")[-1])


def _validate_suite(suite: dict, expected_schema: str) -> None:
    schema = suite.get("feature_schema")
    if schema != expected_schema:
        raise RuntimeError(
            "Unexpected Gram schema; refusing to write a regeneration "
            f"artifact (expected={expected_schema!r}, actual={schema!r})."
        )

    clean = suite["purged_epoch_disjoint_horizons"]["clean_origin_fit_half"]
    checks = {
        "fit-half Gram members": clean.get("n_fit_gram_members", 0),
        "one-step pure correction": clean.get(
            "one_step_sealed_pure_correction", {}
        ).get("n", 0),
        "strict-future clean-origin slice": clean.get(
            "strict_future_slice_pure", {}
        ).get("n", 0),
    }
    missing = [label for label, count in checks.items() if not count]
    if missing:
        raise RuntimeError(
            "The Step 174 engine completed without populating required "
            f"strict-causal clean-origin arm(s): {', '.join(missing)}. "
            "No artifact was written."
        )


def main(argv: list[str] | None = None) -> int:
    _load_env_file()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help="Directory containing the pinned raw_window_*.pkl corpus.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_PATH,
        help="Output JSON path.",
    )
    parser.add_argument(
        "--corpus-end-wid",
        type=int,
        default=None,
        help="Override TEP_STEP174_CORPUS_END_WID (useful for isolated tests).",
    )
    parser.add_argument(
        "--corpus-n",
        type=int,
        default=None,
        help="Override TEP_STEP174_CORPUS_N.",
    )
    parser.add_argument(
        "--training-k",
        type=int,
        default=None,
        help="Override TEP_CAUSAL_RIDGE_K.",
    )
    args = parser.parse_args(argv)

    if args.corpus_end_wid is not None:
        os.environ["TEP_STEP174_CORPUS_END_WID"] = str(args.corpus_end_wid)
    if args.corpus_n is not None:
        os.environ["TEP_STEP174_CORPUS_N"] = str(args.corpus_n)
    if args.training_k is not None:
        os.environ["TEP_CAUSAL_RIDGE_K"] = str(args.training_k)

    # This command is specifically the strict-causal regeneration. Do not
    # let a shell or local dotenv value silently switch it to legacy mode.
    os.environ["TEP_CAUSAL_RIDGE_STRICT_CAUSAL"] = "1"

    results_dir = args.results_dir.resolve()
    corpus = _selected_corpus(results_dir)
    training_k = int(float(os.environ.get("TEP_CAUSAL_RIDGE_K", "16")))
    if len(corpus) <= training_k:
        raise RuntimeError(
            f"Need more than K={training_k} pinned raw windows; found "
            f"{len(corpus)} in {results_dir}. No artifact was written."
        )

    engine = _load_engine()
    from rpi import gps_web

    if not gps_web._ridge_strict_causal_enabled():
        raise RuntimeError("Strict-causal feature mode failed to activate.")

    engine.RESULTS_DIR = results_dir
    engine.ENVELOPE_DIR = results_dir.parent / "sealed_envelopes"
    # The production cache roots derive from this class attribute. Redirect
    # them alongside --results-dir so synthetic or alternate corpora cannot
    # write into the repository's live cache namespace.
    gps_web.PPPProcessor._LATEST_RESULT_PATH = (
        results_dir.parent / "last_ppp_result.json"
    )

    print(
        f"[Step 174b] Strict-causal regeneration: {len(corpus)} windows, "
        f"K={training_k}, results={results_dir}"
    )
    suite = engine._run_sealed_envelope_suite()
    expected_schema = os.environ.get(
        "TEP_STEP174B_EXPECTED_SCHEMA", EXPECTED_PRODUCTION_SCHEMA
    )
    _validate_suite(suite, expected_schema)

    artifact = {
        "step": "step_174b_strict_causal_regeneration",
        "generated_utc": dt.datetime.now(dt.timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        ),
        "feature_mode": "strict-causal",
        "strict_causal": True,
        "corpus": {
            "results_dir": str(results_dir),
            "window_ids": [_window_id(path) for path in corpus],
            "n_windows_selected": len(corpus),
            "end_window_id": _window_id(corpus[-1]),
            "training_k": training_k,
        },
        "feature_schema": suite.get("feature_schema"),
        "feature_keys_sha256": suite.get("feature_keys_sha256"),
        "n_features": suite.get("n_features"),
        "n_stations": suite.get("n_stations"),
        "engine_result": suite,
        "data_recovery_note": (
            "The pinned raw_window_*.pkl corpus is required to regenerate "
            "per-epoch Grams. The current workspace has no such corpus; "
            "archived JSON outputs and sta_sid_hist_step174.npz do not "
            "contain the required station/holdout arrays."
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(artifact, indent=2) + "\n")
    print(f"[Step 174b] Wrote {args.out}")
    print(
        "[Step 174b] Clean-origin pure: "
        f"{suite['purged_epoch_disjoint_horizons']['clean_origin_fit_half']['one_step_sealed_pure_correction']}"
    )
    print(
        "[Step 174b] Strict-future clean-origin: "
        f"{suite['purged_epoch_disjoint_horizons']['clean_origin_fit_half']['strict_future_slice_pure']}"
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except RuntimeError as exc:
        print(f"FATAL: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
