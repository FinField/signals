"""Search a scoring architecture instead of hard-coding one — and prove the gate works.

``finsignals.export.compose_score`` fixes one recipe. ``finsignals.itas`` searches
the factor zoo for a better one, then refuses to hand it over unless it survives
eras the search never saw. This script runs both halves on synthetic data, because
only synthetic data lets you know the right answer in advance:

    signal world   one factor genuinely predicts the target, nine are noise
                   -> the search isolates the real one and the gate stays open
    null world     nothing predicts anything at all
                   -> the search still finds an in-sample winner (any search
                      will), out-of-sample it collapses, and the gate slams shut

The null world is the one to watch. A sweep over twenty architectures always
produces a leader; the question is only whether the leader means anything, and a
single hold-out cannot answer it. PBO can, by re-running the selection across
every way of splitting history in half.

    python examples/architecture_search.py
"""
from __future__ import annotations

import random
import sys
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from finsignals.itas import (  # noqa: E402
    cross_validate,
    gate_verdict,
    mean,
    pbo,
    score_eras,
    search,
    to_config,
)

CONCEPTS = [f"factor_{i}" for i in range(10)]
POOL = [(c, s) for c in CONCEPTS for s in (1, -1)]
ERAS, TICKERS = 40, 60


def world(predictive: bool, seed: int):
    """Panels and targets where ``factor_0`` either carries signal or does not.

    ``noise=3`` against a unit signal is a deliberately poor ratio — roughly what
    equity cross sections actually offer, and low enough that a search will
    happily fit noise if nothing stops it.
    """
    rng = random.Random(seed)
    panels, targets = {}, {}
    for e in range(ERAS):
        era = f"era{e:03d}"
        panel, target = {}, {}
        for i in range(TICKERS):
            ticker = f"T{i} US"
            latent = rng.gauss(0, 1)
            target[ticker] = _d(latent + rng.gauss(0, 3) if predictive else rng.gauss(0, 1))
            features = {"factor_0": _d(latent) if predictive else _d(rng.gauss(0, 1))}
            for concept in CONCEPTS[1:]:
                features[concept] = _d(rng.gauss(0, 1))
            panel[ticker] = features
        panels[era], targets[era] = panel, target
    return panels, targets


def _d(x: float) -> Decimal:
    return Decimal(str(round(x, 6)))


def report(label: str, predictive: bool, seed: int) -> None:
    panels, targets = world(predictive, seed)
    eras = sorted(panels)

    chosen = search(POOL, panels, targets, eras, size=6)
    in_sample = mean(score_eras(chosen, panels, targets, eras)) if chosen else None

    # embargo=0 only because these synthetic eras draw independent targets, so
    # no two target windows overlap. Real eras keep the default embargo of
    # TARGET_HORIZON_ERAS: a 20- or 60-trading-day target leaks across weekly eras.
    folds = cross_validate(POOL, panels, targets, folds=4, size=6, embargo=0)
    out_of_sample = [float(o) for _, o in folds if o is not None]

    # Every single-factor architecture, scored per era: the candidate set the
    # gate is asked about. Sweeping more architectures raises PBO, as it should.
    rows = [[float(x) for x in score_eras([g], panels, targets, eras)] for g in POOL]
    gate = pbo(rows, blocks=8)

    print(f"\n{label}")
    print(f"  architecture   {[f'{c} {s:+d}' for c, s in chosen] or 'none — search declined'}")
    print(f"  in-sample      {float(in_sample):+.4f}" if in_sample is not None else
          "  in-sample      n/a")
    if out_of_sample:
        spread = f"{min(out_of_sample):+.4f} .. {max(out_of_sample):+.4f}"
        print(f"  out-of-sample  {sum(out_of_sample) / len(out_of_sample):+.4f}"
              f"   (per fold {spread})")
    print(f"  PBO            {gate_verdict(gate)}")
    if chosen and predictive:
        print(f"  config         {to_config(chosen)['layers'][0]['factors']}")


if __name__ == "__main__":
    print("Architecture search over a 20-generator pool (10 factors x 2 signs).")
    report("signal world — factor_0 predicts the target", predictive=True, seed=7)
    report("null world — nothing predicts anything", predictive=False, seed=11)
    print("\nThe null world still yields a positive in-sample score. That number is"
          "\nthe reason the gate exists: it is selection luck, and PBO prices it.")
