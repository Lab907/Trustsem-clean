"""Repeatability-based SNR proxy for archived LTF blocks and the exact RF queries."""
import csv
import hashlib
import json
import re
from pathlib import Path
from zipfile import ZipFile

import numpy as np

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parents[2] / "tmp/TrustSem-data-upload/data.zip"


def snr_proxy_db(blocks):
    # With equal deterministic repeats and independent, equal-power noise:
    # after phase alignment, the half-difference estimates one repeat's noise.
    a, b = blocks.astype(np.complex128).reshape(-1, 2, 64).transpose(1, 0, 2)
    cross = (a.conj() * b).mean(axis=1)
    aligned = b * np.exp(-1j * np.angle(cross))[:, None]
    noise = (np.abs(a - aligned)**2).mean(axis=1) / 2
    with np.errstate(divide="ignore", invalid="ignore"):
        return 10 * np.log10(np.abs(cross) / noise)


def summary(values):
    finite = values[np.isfinite(values)]
    percentiles = dict(zip(("p10_db", "median_db", "p90_db"), np.percentile(finite, (10, 50, 90))))
    return dict(total=len(values), finite=len(finite), **percentiles)


def main():
    with (HERE / "results/rf_blocks.csv").open(encoding="utf-8-sig", newline="") as file:
        queries = {}
        for row in csv.DictReader(file):
            if row["phase"] == "evaluation" and row["arm"] == "projection":
                queries.setdefault((int(row["tx"]), int(row["rx"])), []).append(int(row["block"]))
    digest = hashlib.sha256()
    with ARCHIVE.open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            digest.update(chunk)
    assert digest.hexdigest() == json.loads((HERE / "protocol.json").read_text(encoding="utf8"))["archive_sha256"]
    all_blocks, selected, per_link = [], {}, {}
    with ZipFile(ARCHIVE) as z:
        for member in z.namelist():
            match = re.fullmatch(r"data/tx-J(\d+)/rf/rx-J(\d+)/lt\.bin", member)
            if not match:
                continue
            key = tuple(map(int, match.groups()))
            raw = np.frombuffer(z.read(member), dtype="<c8").reshape(-1, 128)
            values = np.concatenate([snr_proxy_db(raw[i:i+2048]) for i in range(0, len(raw), 2048)])
            all_blocks.append(values)
            per_link[member] = {"all": summary(values)}
            if key in queries:
                indices = queries[key]
                assert len(indices) == len(set(indices)) == 256
                selected[key] = values[indices]
                per_link[member]["evaluation"] = summary(selected[key])
    assert set(selected) == set(queries) and len(queries) == 8
    archive = summary(np.concatenate(all_blocks))
    assert archive["total"] == 381649
    receivers = {str(rx): summary(np.concatenate([v for (_, r), v in selected.items() if r == rx]))
                 for rx in (5, 6)}
    result = dict(archive_sha256=digest.hexdigest(),
                  definition="10log10(abs(mean(conj(a)*b))/(mean(abs(a-b_aligned)^2)/2)); two 64-point repeats; finite quantiles in dB; equal weight per recorded block",
                  archive=archive, evaluation=summary(np.concatenate(list(selected.values()))),
                  evaluation_by_receiver=receivers, links=per_link)
    (HERE/"preamble_snr_audit.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
    print(archive, result["evaluation"], receivers)


if __name__ == "__main__":
    main()
