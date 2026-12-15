#!/usr/bin/env python3
"""Rebuild raw_window_*.pkl corpora from archived obs/nav captures.

Replays the production window pipeline (SPP -> measurement extraction ->
PPP-level clock epochs -> _score_clock_prediction) on an obs_archive
window and pickles the resulting _last_holdout_data, matching the live
archive format.

The kriging proxy is replaced by a stub serving station clock series
rebuilt offline (OS Net / EPN RINEX).  raw_series is empty until a
station-series file is supplied.

Usage:
  python3 step_174c_rebuild_window.py \
      --obs ~/tep_recovered/obs_archive/window_1791036304.obs \
      --nav ~/tep_recovered/obs_archive/window_1791036304.nav \
      --workdir /tmp/rebuild/ppp_live \
      --truth ~/tep_recovered/truth_ref.json \
      [--station-series /tmp/station_series/] \
      [--out /tmp/rebuild/results/]
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import os
import pickle
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "rpi"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

logger = logging.getLogger("step174c")


def _load_env_file() -> None:
    env = REPO_ROOT / ".env.local"
    if not env.exists():
        return
    for line in env.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


class ReplayProxy:
    """KrigingProxy stand-in serving rebuilt station series."""

    mode = "replay"

    def __init__(self, raw_series, station_coords):
        self._rs = raw_series
        self.station_coords = station_coords
        self.latest_epoch = {"target": "replay", "kernel": {},
                             "mode": "simulation"}

    def get_raw_series(self):
        return self._rs

    def get_persat(self):
        return {}

    def get_averaged_stations(self):
        return {}


def load_station_series(series_dir: Path, t_end: float | None):
    """Load per-station {t, clk_m} files into the raw_series dict shape.

    The live proxy only ever holds history up to the window's own end;
    _network_accum_prediction anchors at the newest sample carrying t0's
    second-of-day.  A series extending days past the window shifts that
    anchor forward by whole days, so clip at t_end (GPS-absolute s).
    """
    out = {}
    for f in sorted(series_dir.glob("*.npz")):
        sta = f.stem.upper()
        try:
            z = np.load(f)
            t = np.asarray(z["t"], float)
            v = np.asarray(z["clk_m"], float)
            m = np.isfinite(t) & np.isfinite(v)
            if t_end is not None:
                m &= t <= t_end
            if int(m.sum()) >= 2:
                out[sta] = (t[m], v[m])
        except Exception as e:
            logger.warning("station series %s failed: %s", f.name, e)
    return out


def main() -> int:
    _load_env_file()
    logging.basicConfig(level=logging.WARNING,
                        format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--obs", type=Path, required=True)
    ap.add_argument("--nav", type=Path, default=None)
    ap.add_argument("--workdir", type=Path, required=True,
                    help="Staging ppp_live dir (truth_ref.json, "
                         "own_clock_history.json live here)")
    ap.add_argument("--truth", type=Path, required=True)
    ap.add_argument("--station-series", type=Path, default=None)
    ap.add_argument("--station-coords", type=Path, default=None,
                    help="JSON {sta: [lat, lon]} — default: from an "
                         "existing raw_window pkl if given via "
                         "--coords-pkl")
    ap.add_argument("--coords-pkl", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--precise-dir", type=Path, default=None)
    args = ap.parse_args()

    workdir = args.workdir
    workdir.mkdir(parents=True, exist_ok=True)
    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    # Truth
    truth = np.asarray(json.loads(args.truth.read_text())["truth_ecef"],
                       float)

    # Station coords (for the holdout stash)
    station_coords = {}
    if args.station_coords and args.station_coords.exists():
        station_coords = {k: tuple(v) for k, v in
                          json.loads(args.station_coords.read_text()).items()}
    elif args.coords_pkl and args.coords_pkl.exists():
        ref = pickle.loads(args.coords_pkl.read_bytes())
        station_coords = {k: tuple(v) for k, v in
                          (ref.get("station_coords") or {}).items()}

    # Redirect all persistent paths into the staging dir BEFORE the
    # processor is built (its __init__ loads last_ppp_result.json).
    from rpi import gps_web
    gps_web.PPPProcessor._LATEST_RESULT_PATH = (
        workdir / "last_ppp_result.json")

    proc = gps_web.PPPProcessor(
        serial_port="/dev/null", baud=115200,
        capture_seconds=14400, chunk_seconds=900,
        gps_reader=None, kriging_proxy=None,
        ref_ecef=truth)
    proc._tmp = workdir
    proc._ppp_static_truth = truth
    proc._init_ecef = truth
    proc.ref_ecef = truth
    wid = int(args.obs.stem.split("_")[-1])
    proc._cur_window_epoch = wid

    obs_file = workdir / args.obs.name
    if not obs_file.exists():
        obs_file.write_bytes(args.obs.read_bytes())
    nav_file = None
    if args.nav and args.nav.exists():
        nav_file = workdir / args.nav.name
        if not nav_file.exists():
            nav_file.write_bytes(args.nav.read_bytes())
    nav_files = [nav_file] if nav_file else []

    # Station series, clipped to the window's own end like the live
    # buffer (win_epoch is unix; the pkl axes are GPS-absolute =
    # unix - 315964800 + 18; small tail for late-arriving samples).
    raw_series = {}
    if args.station_series and args.station_series.exists():
        t_end = float(wid) - 315964800.0 + 18.0 + 300.0
        raw_series = load_station_series(args.station_series, t_end)
    proc.kriging_proxy = ReplayProxy(raw_series, station_coords)

    logger.info("SPP on %s ...", obs_file.name)
    spp = proc._run_spp(obs_file, nav_file, nav_files)
    if not spp or len(spp) < 8:
        print(f"SPP failed/short ({len(spp) if spp else 0} epochs)")
        return 2
    print(f"SPP: {len(spp)} epochs "
          f"[{spp[0]['sod']:.0f}..{spp[-1]['sod']:.0f}]")

    raw_meas = None
    try:
        from lib.rinex_pseudorange import get_measurements
        from lib.precise_products import load_cached_products
        from gps_web import _parse_obs_date_safe
        precise_pp = None
        oy, om, od = _parse_obs_date_safe(obs_file)
        if oy and args.precise_dir:
            doy = (dt.datetime(oy, om, od)
                   - dt.datetime(oy, 1, 1)).days + 1
            precise_pp = load_cached_products(oy, doy, args.precise_dir)
        raw_meas = get_measurements(
            obs_file, nav_files, truth, precise_products=precise_pp)
        print(f"measurements: {len(raw_meas) if raw_meas else 0} epochs")
    except Exception as e:
        logger.warning("measurement extraction failed: %s", e)

    clk_epochs = None
    if raw_meas:
        try:
            clk_epochs = proc._extract_ppp_clk_epochs(
                obs_file, raw_meas, truth)
            print(f"ppp clk epochs: "
                  f"{len(clk_epochs) if clk_epochs else 0}")
        except Exception as e:
            logger.warning("ppp clk extraction failed: %s", e)

    res = proc._score_clock_prediction(spp, clk_epochs)
    hd = getattr(proc, "_last_holdout_data", None)
    print(f"clock_prediction available={res.get('available')} "
          f"persist_rmse={res.get('persist_rmse_m')}")
    if hd is None:
        print("no _last_holdout_data produced")
        return 3
    hd = dict(hd)
    hd["win_epoch"] = wid
    hd["alpha_star"] = res.get("alpha_fit", {}).get("alpha")
    hd["sel_alpha"] = res.get("sel_alpha")
    hd["persist_rmse"] = res.get("persist_rmse_m")
    out = out_dir / f"raw_window_{wid}.pkl"
    out.write_bytes(pickle.dumps(hd))
    keep = {k: (len(v) if hasattr(v, "__len__") else v)
            for k, v in hd.items()}
    print(f"wrote {out} keys={keep}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
