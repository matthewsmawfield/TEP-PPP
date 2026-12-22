"""Reconstruct the December 2026 supplement for Steps 55 and 56.

The sibling project has both modern and historical exports. Never infer
legacy units from clock magnitude. Restrict the sample to the verified
archive snapshot, including its exact file digests. Local files win.
"""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT.parent / "TEP-GNSS-RINEX" / "data" / "processed"
LOCAL = ROOT / "data" / "ppp_dense"
DEST = ROOT / "data" / "replay2024"
SNAPSHOT = "f952277195fddfa3fdd2f5bf2cf8bba6e717485873996f964bf0002de9c3b467"


def candidate(path):
    with np.load(path) as z:
        if "precise_clock_bias_ns" not in z:
            return "missing"
        x = z["precise_clock_bias_ns"]
        if len(x) != 288 or not np.array_equal(z["timestamps"], np.arange(288)*300):
            return "grid"
        x = x[np.isfinite(x) & (x != 0)]
        if len(x) < 260:
            return "short"
        # The old exporter multiplied a three-decimal float32 field by
        # 3.33564095. Quantisation masks some matches at large offsets.
        raw = np.round(x.astype(float)/3.33564095, 3).astype(np.float32)
        if (raw*np.float32(3.33564095) == x).mean() < .8:
            return "ambiguous"
    return "verified"


def main():
    stations = sorted({p.name[:4] for p in LOCAL.glob("*_2024???.npz")})
    rows, counts = {}, Counter()
    for day in range(1, 367):
        for station in stations:
            name = f"{station}_2024{day:03d}.npz"
            path = SOURCE/name
            if (LOCAL/name).exists() or not path.is_file() or not path.stat().st_size:
                continue
            reason = candidate(path)
            counts[reason] += 1
            if reason == "verified":
                rows[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    payload = json.dumps(rows, sort_keys=True, indent=1)
    if hashlib.sha256(payload.encode()).hexdigest() != SNAPSHOT:
        raise ValueError(f"Archive differs from verified legacy snapshot. Check provenance. {counts}")
    DEST.mkdir(parents=True, exist_ok=True)
    for name in rows:
        link = DEST/name
        if link.exists():
            if not link.samefile(SOURCE/name):
                raise ValueError(f"Refusing to replace {link}")
        else:
            link.symlink_to(os.path.relpath(SOURCE/name, DEST))
    manifest = DEST/"legacy.json"
    if not manifest.exists():
        manifest.write_text(payload)
    elif manifest.read_text() != payload:
        raise ValueError("Unexpected manifest in replay directory")
    print(counts)


if __name__ == "__main__":
    main()
