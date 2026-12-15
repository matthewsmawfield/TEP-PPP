"""Check published Step 174 scores without loading raw data or verifying seals."""
import json
from math import isclose
from pathlib import Path
from statistics import mean

OUTPUTS = Path(__file__).resolve().parents[1] / "results" / "outputs"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check(root=OUTPUTS):
    def load(name):
        return json.loads((root / (name + ".json")).read_text(encoding="utf-8"))

    walk = load("step_174_sealed_envelope_prediction")["walk_forward_sealed_envelopes"]
    rows = walk["per_window_records"]
    require(len({r["eval_window_id"] for r in rows}) == len(rows) == 24,
            "Expected 24 distinct retrospective evaluation windows")
    scores = [r["full_causal_sealed_pct"] for r in rows]
    require(all(r["eval_window_id"] > r["seal_cutoff_window_id"] for r in rows)
            and min(scores) > 0 and round(mean(scores), 2) == 42.66,
            "Retrospective scores differ from the published result")

    live = load("step_174_live_ledger")["per_envelope_first"]
    audit = load("sealed_lattice_audit")
    lattice = audit["per_envelope"]
    require(live.keys() == lattice.keys() and len(live) == 120,
            "Expected identical sets of 120 scored envelopes")
    pairs, first, replay, window_ids = [], [], [], set()
    for key, entry in lattice.items():
        windows = entry["windows"]
        ids = [w["window_id"] for w in windows]
        require(ids and len(ids) == len(set(ids)) == entry["n_post_windows"]
                and ids == sorted(ids) and ids[0] > entry["cutoff_window"]
                and live[key]["window_id"] == ids[0], f"Window mismatch for {key}")
        window_ids.update(ids)
        first.append(live[key]["frozen_pct"])
        replay.append(windows[0]["pct"])
        pairs.extend(w["pct"] for w in windows)

    require(len(pairs) == audit["n_envelope_window_pairs"] == 7262
            and len(window_ids) == audit["n_windows_scored"] == 122
            and isclose(mean(pairs), audit["pooled_pairs"]["mean_pct"]),
            "Lattice totals differ from the recorded aggregate")
    for label, series, wins, gain in [("Live", first, 116, 29.01),
                                      ("Replay", replay, 113, 28.65)]:
        require(sum(x > 0 for x in series) == wins and round(mean(series), 2) == gain,
                f"{label} first-window scores differ from the manuscript")
        print(f"{label} first windows: {wins}/120 positive, mean {gain:+.2f}%")
    require(sum(a != b for a, b in zip(first, replay)) == 60,
            "First-window discrepancy count changed")
    print("60 scores differ for identical envelope/window keys.")
    print("Checked 24 retrospective origins and 7,262 saved pairs across 122 windows.")
    print("This checks recorded scores only. Raw observations and seals were not verified.")


if __name__ == "__main__":
    check()
