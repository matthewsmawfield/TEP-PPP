#!/usr/bin/env python3
"""Step 182 — prospective epoch-disjoint forward-skill scorer.

This replays the Step 180 design against an archived
``raw_window_*.pkl`` corpus:

* the initial training ring is the newest K windows whose holdout ended
  before the commitment instant;
* every later window is evaluation data, even if part of the window began
  before the commitment instant;
* clean-origin weights are trained only on member fit-half Grams;
* the ridge penalty is selected at seal time on the newest member's
  holdout Gram, before that seal scores any evaluation window;
* the primary arm is the untapered pure TEP correction versus persistence;
* every seal/evaluation pair is emitted as an auditable record, including
  lead time and the strict-future zero-training-coverage slice.
Only epochs strictly after both commitment and penalty selection contribute
to the decision. These are reconstructed weights, not verified live envelopes.

The scorer deliberately uses the production strict-causal feature builder and
Gram-cache code.  Each replay uses a fresh temporary cache so changed sampling
thresholds or replacement observations cannot reuse an earlier fit.
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import json
import os
import pickle
import sys
import time
import tempfile
from unittest.mock import patch
from pathlib import Path

import numpy as np
from scipy.linalg import eigh

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
ENV_PATH = REPO_ROOT / ".env.local"
ENGINE_PATH = Path(__file__).with_name("step_174_sealed_envelope_prediction.py")
DEFAULT_RESULTS_DIR = REPO_ROOT / "data" / "ppp_live" / "results"
DEFAULT_OUT_PATH = (
    REPO_ROOT / "results" / "outputs" / "step_182_prospective_forward_score.json"
)
PREREG_PATH = (
    REPO_ROOT / "results" / "outputs" / "step_180_prospective_preregistration.json"
)
LAM_GRID = (
    10000.0, 50000.0, 200000.0, 1000000.0, 2000000.0,
    5000000.0, 10000000.0, 20000000.0,
)
LEAD_BINS_MIN = (0.0, 20.0, 40.0, 60.0, 90.0, 120.0, np.inf)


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
        "tep_step_174_engine_for_182", ENGINE_PATH
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load Step 174 engine from {ENGINE_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _window_id(path: Path) -> int:
    stem = path.stem
    for prefix in ("last_result_window_", "raw_window_"):
        if stem.startswith(prefix):
            return int(stem[len(prefix):])
    return int(stem.split("_")[-1])


def _parse_utc(text: str) -> dt.datetime:
    return dt.datetime.fromisoformat(text.replace("Z", "+00:00")).astimezone(
        dt.timezone.utc
    )


def _iso_unix(ts: float) -> str:
    return dt.datetime.fromtimestamp(ts, dt.timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )


def _window_extents(path: Path) -> tuple[float, float]:
    d = pickle.loads(path.read_bytes())
    try:
        t_ho = np.asarray(d["t_ho"], float).ravel()
        pre = np.asarray(d["t_pre"], float).ravel()
        for epochs in (pre, t_ho):
            if not epochs.size or not np.isfinite(epochs).all() or np.any(np.diff(epochs) <= 0):
                raise ValueError("Invalid epoch sequence")
        if pre[-1] > t_ho[0]:
            raise ValueError("Fit extends into holdout")
        return float(t_ho[0]), float(t_ho[-1])
    finally:
        del d


def _commitment_from_prereg(path: Path = PREREG_PATH) -> tuple[str, str | None]:
    if not path.exists():
        raise RuntimeError(f"Step 180 preregistration not found: {path}")
    d = json.loads(path.read_text())
    committed = d.get("protocol", {}).get("committed_utc")
    if not committed:
        raise RuntimeError(f"Step 180 preregistration lacks committed_utc: {path}")
    return committed, d.get("commitment_sha256")


def select_prospective_corpus(
    results_dir: Path, commitment_utc: str, training_k: int
) -> dict:
    """Select the frozen pre-commitment training ring and post-commitment evals.

    A window is evaluation data when its holdout ends after the commitment
    instant.  This is intentionally conservative for windows straddling the
    commitment: they are never admitted to the initial training ring.
    """
    if training_k < 1:
        raise ValueError("training_k must be positive")
    commitment_epoch = _parse_utc(commitment_utc).timestamp()
    paths = sorted(results_dir.glob("raw_window_*.pkl"), key=lambda p: p.name)
    if not paths:
        raise RuntimeError(f"No raw_window_*.pkl files found in {results_dir}")

    rows = []
    for path in paths:
        try:
            ho_start, ho_end = _window_extents(path)
        except Exception as exc:
            raise RuntimeError(f"Unreadable window {path.name}") from exc
        rows.append(
            {
                "path": path,
                "window_id": _window_id(path),
                "holdout_start_epoch": ho_start,
                "holdout_end_epoch": ho_end,
                "precommitment_complete": ho_end <= commitment_epoch,
            }
        )
    rows.sort(key=lambda r: r["holdout_end_epoch"])
    if any(a["holdout_end_epoch"] >= b["holdout_end_epoch"] or
           a["window_id"] >= b["window_id"] for a, b in zip(rows, rows[1:])):
        raise RuntimeError("Window IDs must follow strictly increasing holdout ends")
    pre = [r for r in rows if r["precommitment_complete"]]
    post = [r for r in rows if not r["precommitment_complete"]]
    if len(pre) < training_k:
        raise RuntimeError(
            f"Need at least K={training_k} complete pre-commitment windows; "
            f"found {len(pre)} in {results_dir}"
        )
    if not post:
        raise RuntimeError(
            "No post-commitment evaluation windows found: no prospective "
            "score can be computed yet"
        )

    training = pre[-training_k:]
    selected = training + post
    return {
        "commitment_utc": commitment_utc,
        "commitment_epoch": commitment_epoch,
        "training_k": training_k,
        "training_window_ids": [r["window_id"] for r in training],
        "evaluation_window_ids": [r["window_id"] for r in post],
        "selected": selected,
        "n_complete_precommitment_windows": len(pre),
        "n_postcommitment_windows": len(post),
    }


def _aligned_gram(keys, xtx, xtr, k_idx):
    ii_local = np.asarray([k_idx.get(k, -1) for k in keys], np.int64)
    sel = ii_local >= 0
    if not np.any(sel):
        return None
    ii = ii_local[sel]
    return (
        ii,
        xtx.astype(np.float64, copy=False)[np.ix_(sel, sel)],
        xtr.astype(np.float64, copy=False)[sel],
    )


def _objective(w, xv, rv):
    return float(w @ xv @ w + 2.0 * w @ rv)


def _pct_improvement(residual, correction, baseline_rmse, mask=None):
    rr = residual if mask is None else residual[mask]
    dd = correction if mask is None else correction[mask]
    if len(rr) == 0:
        return None
    pr = float(np.sqrt(np.mean(rr ** 2))) if mask is not None else baseline_rmse
    if pr <= 0:
        return None
    rm = float(np.sqrt(np.mean((rr + dd) ** 2)))
    return (1.0 - rm / pr) * 100.0


def _day_clustered_ci(values, window_ids, nboot=10000):
    arr = np.asarray(values, dtype=float)
    if len(arr) < 2:
        return {"n_days": len(set(window_ids)), "ci95_pct": None}
    days = np.asarray([
        int(dt.datetime.fromtimestamp(float(w), dt.timezone.utc).timestamp() // 86400)
        for w in window_ids
    ])
    uniq = np.asarray(sorted(set(days)))
    if len(uniq) < 2:
        return {"n_days": int(len(uniq)), "ci95_pct": None}
    grouped = [arr[days == day] for day in uniq]
    rng = np.random.default_rng(20261029)
    means = np.empty(nboot, dtype=float)
    for i in range(nboot):
        draw = rng.integers(0, len(grouped), len(grouped))
        vals = np.concatenate([grouped[int(j)] for j in draw])
        means[i] = float(np.mean(vals))
    return {
        "n_days": int(len(uniq)),
        "ci95_pct": [
            round(float(np.quantile(means, 0.025)), 3),
            round(float(np.quantile(means, 0.975)), 3),
        ],
    }


def _epoch_disjoint_one_step(records):
    one = [r for r in records if r["step_ahead"] == 1
           and r["strict_future_pure_pct_improvement"] is not None]
    one.sort(key=lambda r: r["eval_holdout_start_epoch"])
    chosen = []
    last_end = -np.inf
    for rec in one:
        if rec["eval_holdout_start_epoch"] > last_end:
            chosen.append(rec)
            last_end = rec["eval_holdout_end_epoch"]
    return chosen


def _lead_bin(lead_min):
    edges = LEAD_BINS_MIN
    labels = ["lt_20", "20_40", "40_60", "60_90", "90_120", "gt_120"]
    for i, label in enumerate(labels):
        if edges[i] <= lead_min < edges[i + 1]:
            return label
    return labels[-1]


def _corrections(raw, stack, taper, blend, cap):
    # Use the same uncentred linear map as the validation objective. The
    # legacy batch helper subtracts the mean of the completed holdout.
    return (np.clip(raw, -cap, cap),
            np.clip(stack + blend * taper * (raw - stack), -cap, cap))


def run_prospective_score(
    results_dir: Path, out_path: Path, commitment_utc: str | None = None,
    training_k: int = 16, max_lead_steps: int = 12,
) -> dict:
    if max_lead_steps < 1:
        raise ValueError("max_lead_steps must be positive")
    with patch.dict(os.environ, TEP_CAUSAL_RIDGE_STRICT_CAUSAL="1"):
        engine = _load_engine()
        from rpi import gps_web
        with tempfile.TemporaryDirectory(prefix="step182-") as cache, patch.object(
            gps_web.PPPProcessor, "_LATEST_RESULT_PATH", Path(cache) / "last_ppp_result.json"
        ):
            return _score(engine, results_dir, out_path, commitment_utc,
                          training_k, max_lead_steps)


def _score(
    engine,
    results_dir: Path,
    out_path: Path,
    commitment_utc: str | None = None,
    training_k: int = 16,
    max_lead_steps: int = 12,
) -> dict:
    t0 = time.time()
    custom_cutoff = commitment_utc is not None
    if custom_cutoff:
        commitment_sha = None
    else:
        commitment_utc, commitment_sha = _commitment_from_prereg()

    from rpi import gps_web
    from rpi.gps_web import (
        _env_float,
        _ridge_feature_dict,
        _ridge_stats_load_or_build,
        _ridge_stats_fit_load_or_build,
    )

    if not gps_web._ridge_strict_causal_enabled():
        raise RuntimeError("Strict-causal feature mode failed to activate.")

    results_dir = results_dir.resolve()
    engine.RESULTS_DIR = results_dir
    engine.ENVELOPE_DIR = results_dir.parent / "sealed_envelopes"

    selection = select_prospective_corpus(results_dir, commitment_utc, training_k)
    rows = selection["selected"]
    valid_pairs = [(r["window_id"], r["path"], r) for r in rows]

    key_sets = []
    usable_pairs = []
    for wid, pklp, row in valid_pairs:
        try:
            s_i = _ridge_stats_load_or_build(pklp)
        except Exception:
            continue
        if s_i is None:
            continue
        key_sets.append(set(s_i[0]))
        usable_pairs.append((wid, pklp, row))
    if len(usable_pairs) != len(valid_pairs):
        missing = sorted(set(w for w, _, _ in valid_pairs) - set(w for w, _, _ in usable_pairs))
        raise RuntimeError(f"Gram construction failed for window(s): {missing}")

    d_last = pickle.loads(usable_pairs[-1][1].read_bytes())
    h_last = np.asarray(d_last["t_ho"], float) - float(np.asarray(d_last["t_pre"], float)[-1])
    feats_last = _ridge_feature_dict(h_last, d_last)
    key_sets.append(set(feats_last.keys()))
    station_coords = dict(d_last.get("station_coords") or {})
    del d_last, feats_last

    keys_u = sorted(set().union(*key_sets))
    k_idx = {k: i for i, k in enumerate(keys_u)}
    f = len(keys_u)
    cap = _env_float("TEP_CAUSAL_RIDGE_CAP_M", 8.0)
    blend = _env_float("TEP_CAUSAL_RIDGE_BLEND", 1.0)
    hl = _env_float("TEP_CAUSAL_RIDGE_HL", 1.25)
    decay = np.float32(0.5 ** (1.0 / max(hl, 1e-9)))

    print(
        f"[Step 182] scoring {len(usable_pairs)} windows "
        f"({training_k} training + {len(usable_pairs) - training_k} eval), f={f}",
        flush=True,
    )

    XTX_c = np.zeros((f, f), dtype=np.float32)
    XTR_c = np.zeros(f, dtype=np.float32)
    seals = {}
    n_fit_members = 0
    for idx_w, (wid, pklp, row) in enumerate(usable_pairs):
        if idx_w >= training_k:
            try:
                ev, V = eigh(XTX_c.astype(np.float64))
                c = V.T @ (-XTR_c.astype(np.float64))
                w_grid = {L: V @ (c / (ev + L)) for L in LAM_GRID}

                newest_path = usable_pairs[idx_w - 1][1]
                s_val = _ridge_stats_load_or_build(newest_path)
                aligned = _aligned_gram(*s_val[:3], k_idx) if s_val is not None else None
                if aligned is None:
                    raise RuntimeError(f"Missing validation Gram for {newest_path.name}")
                iv, xv, rv = aligned
                scores = [_objective(w_grid[L][iv], xv, rv) for L in LAM_GRID]
                if not np.isfinite(scores).all():
                    raise RuntimeError(f"Invalid validation scores before window {wid}")
                lam = float(LAM_GRID[int(np.argmin(scores))])

                prev_wid, _, prev_row = usable_pairs[idx_w - 1]
                seals[idx_w] = {
                    "seal_index": idx_w,
                    "seal_cutoff_window_id": prev_wid,
                    "seal_training_holdout_end_epoch": float(
                        prev_row["holdout_end_epoch"]
                    ),
                    "lambda": lam,
                    "weight": w_grid[lam],
                }
            except np.linalg.LinAlgError as exc:
                raise RuntimeError(f"Ridge fit failed before window {wid}") from exc

        # The final evaluation cannot train another seal.
        if idx_w == len(usable_pairs) - 1:
            break
        s_fit = _ridge_stats_fit_load_or_build(pklp)
        aligned = _aligned_gram(*s_fit, k_idx) if s_fit is not None else None
        if aligned is None:
            raise RuntimeError(f"Missing fit Gram for window {wid}. Check sampling cadence "
                               "and TEP_RIDGE_FIT_MIN_EPOCHS.")
        ii, xf, rf = aligned
        if not (np.isfinite(xf).all() and np.isfinite(rf).all() and np.trace(xf) > 0):
            raise RuntimeError(f"Invalid fit Gram for window {wid}")
        XTX_c *= decay
        XTR_c *= decay
        XTX_c[np.ix_(ii, ii)] += decay * xf.astype(np.float32)
        XTR_c[ii] += decay * rf.astype(np.float32)
        n_fit_members += 1
    del XTX_c, XTR_c

    if not seals:
        raise RuntimeError("No clean-origin seals could be constructed")

    min_future_epochs = int(float(os.environ.get(
        "TEP_STEP182_MIN_FUTURE_EPOCHS", "600"
    )))
    if min_future_epochs < 1:
        raise ValueError("TEP_STEP182_MIN_FUTURE_EPOCHS must be positive")
    records = []
    for j in range(training_k, len(usable_pairs)):
        wid_j, pklp_j, row_j = usable_pairs[j]
        d = pickle.loads(pklp_j.read_bytes())
        t_ho = np.asarray(d["t_ho"], float).ravel()
        t_pre = np.asarray(d["t_pre"], float).ravel()
        h = t_ho - float(t_pre[-1])
        feats = _ridge_feature_dict(h, d)
        r = (
            np.asarray(d["persist_pred"], float).ravel()
            - np.asarray(d["b_ho"], float).ravel()
        )
        stack_unc = np.asarray(d["stack_unc"], float).ravel()
        eval_ho_start = float(t_ho[0])
        eval_ho_end = float(t_ho[-1])
        del d

        Xl = np.zeros((len(h), f), dtype=np.float64)
        for key, value in feats.items():
            col = k_idx.get(key)
            if col is not None and len(value) == len(h):
                Xl[:, col] = value
        del feats
        if not (np.isfinite(Xl).all() and np.isfinite(r).all()
                and np.isfinite(stack_unc).all() and len(r) == len(stack_unc) == len(h)):
            raise RuntimeError(f"Invalid evaluation data for window {wid_j}")
        taper = engine._ridge_wv(h)

        for eval_idx in range(training_k, j + 1):
            step_ahead = j - eval_idx + 1
            if step_ahead > max_lead_steps or eval_idx not in seals:
                continue
            sm = seals[eval_idx]
            dep_pure, dep_cmp = _corrections(Xl @ sm["weight"], stack_unc, taper, blend, cap)
            cutoff = max(selection["commitment_epoch"], sm["seal_training_holdout_end_epoch"])
            m_future = t_ho > cutoff
            n_future = int(np.sum(m_future))
            pr = pure_pct = cmp_pct = None
            if n_future >= min_future_epochs:
                pr = float(np.sqrt(np.mean(r[m_future] ** 2)))
                if pr > 0:
                    pure_pct = _pct_improvement(r[m_future], dep_pure[m_future], pr)
                    cmp_pct = _pct_improvement(r[m_future], dep_cmp[m_future], pr)
                    if not np.isfinite([pure_pct, cmp_pct]).all():
                        raise RuntimeError(f"Invalid score for window {wid_j}")
            lead_s = float(wid_j - sm["seal_cutoff_window_id"])
            records.append(
                {
                    "eval_window_id": int(wid_j),
                    "seal_cutoff_window_id": int(sm["seal_cutoff_window_id"]),
                    "step_ahead": int(step_ahead),
                    "lead_s": round(lead_s, 3),
                    "lead_min": round(lead_s / 60.0, 3),
                    "lead_bin": _lead_bin(lead_s / 60.0),
                    "lambda": sm["lambda"],
                    "eval_holdout_start_epoch": eval_ho_start,
                    "eval_holdout_end_epoch": eval_ho_end,
                    "cutoff_epoch": float(cutoff),
                    "first_future_epoch": float(t_ho[m_future][0]) if n_future else None,
                    "persist_rmse_m": round(pr, 6) if pr is not None else None,
                    "pure_pct_improvement_vs_persistence": (
                        round(pure_pct, 4) if pure_pct is not None else None
                    ),
                    "composite_pct_improvement_vs_persistence": (
                        round(cmp_pct, 4) if cmp_pct is not None else None
                    ),
                    "strict_future_n_epochs": n_future,
                    "strict_future_pure_pct_improvement": pure_pct,
                }
            )
        del Xl
        print(f"  eval {wid_j} ({time.time() - t0:.0f}s)", flush=True)

    eligible = [r for r in records if r["strict_future_pure_pct_improvement"] is not None]
    one_step = [r for r in eligible if r["step_ahead"] == 1]
    one_pure = [r["pure_pct_improvement_vs_persistence"] for r in one_step]
    one_cmp = [r["composite_pct_improvement_vs_persistence"] for r in one_step]
    strict_vals = [
        r["strict_future_pure_pct_improvement"]
        for r in records
        if r["strict_future_pure_pct_improvement"] is not None
    ]
    disjoint = _epoch_disjoint_one_step(records)
    disjoint_vals = [r["strict_future_pure_pct_improvement"] for r in disjoint]
    disjoint_ids = [r["eval_window_id"] for r in disjoint]

    lead_ladder = {}
    for label in ["lt_20", "20_40", "40_60", "60_90", "90_120", "gt_120"]:
        vals = [
            r["pure_pct_improvement_vs_persistence"]
            for r in eligible
            if r["lead_bin"] == label
        ]
        if vals:
            lead_ladder[label] = engine._summary_stats(vals, block_len=4)

    lambda_counts = {
        str(L): sum(1 for sm in seals.values() if sm["lambda"] == L)
        for L in LAM_GRID
        if any(sm["lambda"] == L for sm in seals.values())
    }
    mean_disjoint = float(np.mean(disjoint_vals)) if disjoint_vals else None
    if len(disjoint_vals) >= 30 and mean_disjoint is not None and mean_disjoint <= 0.0:
        falsification_status = "refuted_at_deployed_cadence"
    elif len(disjoint_vals) >= 30:
        falsification_status = "not_refuted_at_deployed_cadence"
    else:
        falsification_status = "pending_insufficient_epoch_disjoint_windows"

    out = {
        "step": "step_182_prospective_forward_score",
        "generated_utc": dt.datetime.now(dt.timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        ),
        "elapsed_s": round(time.time() - t0, 1),
        "feature_mode": "strict-causal",
        "commitment": {
            "source": None if custom_cutoff else str(PREREG_PATH),
            "mode": "custom_replay" if custom_cutoff else "preregistered_cutoff_replay",
            "live_envelopes_verified": False,
            "scoring_rule": "t > max(commitment, validation end), no holdout demeaning",
            "min_future_epochs": min_future_epochs,
            "committed_utc": commitment_utc,
            "commitment_sha256": commitment_sha,
            "selection_rule": (
                "newest K windows with holdout_end <= commitment form the "
                "initial training ring; every window whose holdout ends "
                "after commitment is evaluation data"
            ),
        },
        "corpus": {
            "results_dir": str(results_dir),
            **{k: v for k, v in selection.items() if k != "selected"},
            "n_windows_scored_in_stream": len(usable_pairs),
            "feature_keys_sha256": engine.hashlib.sha256(
                ("\n".join(keys_u)).encode()
            ).hexdigest(),
            "n_features": f,
            "n_stations_in_last_window": len(station_coords),
            "n_fit_gram_members": n_fit_members,
        },
        "seals": {
            "n_seals": len(seals),
            "lambda_grid": list(LAM_GRID),
            "lambda_selection": "newest-member holdout Gram at seal time",
            "lambda_pick_counts": lambda_counts,
        },
        "primary_metrics": {
            "one_step_pure_vs_persistence": engine._summary_stats(
                one_pure, block_len=4
            ),
            "one_step_composite_vs_persistence": engine._summary_stats(
                one_cmp, block_len=4
            ),
            "strict_future_pure_vs_persistence": engine._summary_stats(
                strict_vals, block_len=4
            ),
            "lead_ladder_pure": lead_ladder,
        },
        "falsification_rule_evaluation": {
            "epoch_disjoint_one_step_window_ids": disjoint_ids,
            "epoch_disjoint_one_step_pure": engine._summary_stats(
                disjoint_vals, block_len=1
            ),
            "day_clustered_bootstrap": _day_clustered_ci(
                disjoint_vals, disjoint_ids
            ),
            "n_epoch_disjoint_windows": len(disjoint_vals),
            "mean_pure_pct": (
                round(mean_disjoint, 4) if mean_disjoint is not None else None
            ),
            "status": falsification_status,
        },
        "records": records,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    print(f"[Step 182] wrote {out_path}")
    print(
        "[Step 182] one-step pure: "
        f"{out['primary_metrics']['one_step_pure_vs_persistence']}"
    )
    return out


def main(argv: list[str] | None = None) -> int:
    _load_env_file()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    parser.add_argument("--commitment-utc", default=None)
    parser.add_argument("--training-k", type=int, default=16)
    parser.add_argument("--max-lead-steps", type=int, default=12)
    args = parser.parse_args(argv)
    run_prospective_score(
        results_dir=args.results_dir,
        out_path=args.out,
        commitment_utc=args.commitment_utc,
        training_k=args.training_k,
        max_lead_steps=args.max_lead_steps,
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except RuntimeError as exc:
        print(f"FATAL: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
