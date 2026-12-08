"""Fit and deploy matched previous-sweep endpoint PMFs, with cold-start fallback."""
from __future__ import annotations

import json
from pathlib import Path

from tools.iv_repeat_endpoint_transition import fit_transition, predict_transition
from tools.iv_onset_repeat_persistence import persistence_pmf

SCHEMA = "clotho-repeat-history-pmf-v1"

def fit(rows, *, n_bins=22, alpha=5., bandwidth=2.):
    """Rows are (strictly available previous bin or None, observed current bin)."""
    transition = fit_transition(rows, n_bins=n_bins, alpha=alpha, bandwidth=bandwidth)
    return {"schema": SCHEMA, "transition": transition}

def predict(model, previous_bin):
    """Given only a fitted object and an as-of previous endpoint, return raw PMFs."""
    if not isinstance(model, dict) or set(model) != {"schema", "transition"} or model["schema"] != SCHEMA:
        raise ValueError("unrecognized repeat history model")
    transition = model["transition"]
    marginal = predict_transition(transition, None)
    return {
        "unconditional": marginal,
        "persistence": persistence_pmf(previous_bin, marginal),
        "spread_persistence": persistence_pmf(previous_bin, marginal, step_weights=(.5, .5)),
        "transition": predict_transition(transition, previous_bin),
    }

def _read(file):
    return json.loads(Path(file).read_bytes())

def _write(file, value):
    Path(file).write_text(json.dumps(value, sort_keys=True, separators=(",",":"), allow_nan=False)+"\n", encoding="utf-8")

def main():
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(dest="mode", required=True)
    train = subs.add_parser("fit")
    train.add_argument("--train", required=True)
    train.add_argument("--model", required=True)
    train.add_argument("--bins", default=22, type=int)
    pred = subs.add_parser("predict")
    pred.add_argument("--model", required=True)
    pred.add_argument("--queries", required=True)
    pred.add_argument("--out", required=True)
    a = p.parse_args()
    if a.mode == "fit":
        _write(a.model, fit(_read(a.train), n_bins=a.bins))
    else:
        model, queries = _read(a.model), _read(a.queries)
        if not isinstance(queries, list):
            raise ValueError("queries must be a list of prior bin values")
        _write(a.out, [predict(model, prior) for prior in queries])

if __name__ == "__main__":
    main()
