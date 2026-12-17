"""Inference-Time Architecture Search for Signals scoring architectures.

:func:`finsignals.export.compose_score` hard-codes one recipe
(``momentum_252d - momentum_63d``) while :mod:`finsignals.factors` mints a zoo of
eleven. Which subset, in which direction, fused how — that is an architecture,
and this module searches it instead of guessing it, following Archon
(arXiv:2409.15254): declare the architecture as a JSON config, search the config
space against a held-out objective, and gate the winner on a falsifiable test.

The component mapping, Archon term on the left:

===============  =========================================================
generator        one factor concept + sign, producing a candidate ranking
fuser            :func:`fuse` — mean rank across candidates (rank space,
                 because Numerai scores the cross-sectional order only)
ranker           :func:`finsignals.export.rank_signal`, unchanged
critic           :func:`era_corr` — per-era rank correlation with the target
verifier         :func:`expanding_era_splits` — era-wise CV, never trains on
                 an era at or after the one it scores, nor on one whose
                 target window overlaps it (the embargo)
unit test        :func:`pbo` — probability of backtest overfitting (CSCV);
                 an architecture that fails the gate does not ship
===============  =========================================================

Search is greedy ensemble selection with replacement (Caruana et al. 2004)
over out-of-sample era scores, not stacking and not numeric weight fitting:
on data this noisy those overfit the validation split, and greedy selection is
the robust choice that AutoML systems settle on. Archon's Bayesian optimizer
needs a surrogate model and pays off above roughly twenty evaluations; the
factor zoo is small enough that greedy sweeps it exactly, so the dependency
buys nothing here. Swap in a surrogate when the space outgrows the sweep.

Exactness boundary: scores, fusion and correlations stay Decimal, so a chosen
architecture reproduces byte-identically and the signals it mints keep stable
CIDs. :func:`pbo` alone uses float — it needs a logit, it is a search-time
diagnostic, and nothing it returns is ever minted as a fact.
"""
from __future__ import annotations

import itertools
import math
from decimal import Decimal, localcontext, ROUND_HALF_EVEN
from typing import Iterable, Optional, Sequence

PRECISION = 28

# A panel is one era: {ticker: {concept: Decimal}}. A target map is
# {ticker: Decimal} for the same era. Eras are keyed by an ordered label
# (an ISO Friday, matching Numerai's weekly eras).
Panel = dict[str, dict[str, Decimal]]
Targets = dict[str, Decimal]

# How many weekly eras one era's target spans. Numerai Signals targets are
# forward returns: 20D2L covers 20 trading days after a 2-day lag (4 eras), and
# payouts are scored on 60D2L, 60 trading days (12 eras) — "Both scores use the
# Jupiter 60D2L target" (docs.numer.ai/numerai-signals/scoring). An era's target
# window overlaps those of the next 11 eras, so splits must leave at least that
# many eras between the last one trained on and the first one scored. The
# default covers the scored 60D target and therefore the 20D one; pass
# ``embargo=4`` when searching against 20D targets only.
TARGET_HORIZON_ERAS = 12


def candidate(panel: Panel, concept: str, sign: int) -> dict[str, Decimal]:
    """One generator's ranking: tickers ranked on ``sign * panel[concept]``.

    Tickers missing the concept are dropped rather than defaulted, so a factor
    is never credited for coverage it does not have. Ranks land in (0,1) and
    **tied values share the average rank** rather than being split on ticker.

    Splitting them would be the more obvious choice — it is what
    :func:`finsignals.export.rank_signal` does, and it has to, because a
    submission needs a total order. But inside the search that same tie-break
    is poison: it writes alphabetical order into the signal, where the critic
    cannot tell it apart from information. The clearest symptom is a factor
    paired with its own inverse, which should fuse to a flat line carrying
    nothing and instead scored a *perfect* correlation on real data, because
    both halves smuggled the same ticker order through. Break ties once, at
    the submission step, and never before.
    """
    raw = {
        ticker: features[concept] * sign
        for ticker, features in panel.items()
        if concept in features
    }
    return _average_ranks(raw)


def fuse(rankings: Sequence[dict[str, Decimal]]) -> dict[str, Decimal]:
    """Archon's fuser in rank space: mean rank over the candidate rankings.

    A ticker absent from a ranking scores a neutral ``1/2`` there, so partial
    coverage neither rewards nor punishes it. Returns the fused score per
    ticker (rank it with :func:`finsignals.export.rank_signal` to submit).
    Empty input gives an empty result.
    """
    if not rankings:
        return {}
    tickers = sorted({t for r in rankings for t in r})
    half = Decimal(1) / Decimal(2)
    n = Decimal(len(rankings))
    out: dict[str, Decimal] = {}
    with localcontext(prec=PRECISION, rounding=ROUND_HALF_EVEN):
        for ticker in tickers:
            out[ticker] = sum((r.get(ticker, half) for r in rankings), Decimal(0)) / n
    return out


def architecture_ranking(panel: Panel, arch: Sequence[tuple[str, int]]) -> dict[str, Decimal]:
    """Run a whole architecture over one era: generators, then the fuser.

    ``arch`` is the generator list — ``(concept, sign)`` pairs, repeats allowed,
    a repeat being how greedy selection expresses a weight. Order does not
    change the result; the fuser is a mean.
    """
    return fuse([candidate(panel, concept, sign) for concept, sign in arch])


def era_corr(signal: dict[str, Decimal], targets: Targets) -> Optional[Decimal]:
    """The critic: rank correlation between a signal and the era's target.

    Both sides are rank-transformed and then correlated (Spearman as Pearson on
    ranks), which is what Numerai's correlation rewards and which no monotone
    rescaling of the signal can move. Scored on the tickers present in both.
    None when fewer than three overlap or either side has no dispersion —
    and dispersion is judged after tie-aware ranking, so a flat signal reads as
    the nothing it is instead of borrowing an order from the ticker names.
    """
    shared = sorted(set(signal) & set(targets))
    if len(shared) < 3:
        return None
    x = _average_ranks({t: signal[t] for t in shared})
    y = _average_ranks({t: targets[t] for t in shared})
    with localcontext(prec=PRECISION, rounding=ROUND_HALF_EVEN):
        n = Decimal(len(shared))
        mx = sum((x[t] for t in shared), Decimal(0)) / n
        my = sum((y[t] for t in shared), Decimal(0)) / n
        cov = sum(((x[t] - mx) * (y[t] - my) for t in shared), Decimal(0))
        vx = sum(((x[t] - mx) ** 2 for t in shared), Decimal(0))
        vy = sum(((y[t] - my) ** 2 for t in shared), Decimal(0))
        if vx == 0 or vy == 0:
            return None
        return cov / (vx * vy).sqrt()


def _average_ranks(values: dict[str, Decimal]) -> dict[str, Decimal]:
    """Ranks in (0,1) where equal values share the mean of the ranks they span.

    Standard rank-with-ties. The property that matters here is what it does to a
    signal with no dispersion: every entry gets the same rank, so the variance
    downstream is zero and :func:`era_corr` correctly reports None. Assigning
    distinct ranks to tied values would instead hand back whatever order the
    keys happen to sort in.
    """
    keys = sorted(values, key=lambda k: (values[k], k))
    n = len(keys)
    out: dict[str, Decimal] = {}
    with localcontext(prec=PRECISION, rounding=ROUND_HALF_EVEN):
        start = 0
        while start < n:
            stop = start
            while stop + 1 < n and values[keys[stop + 1]] == values[keys[start]]:
                stop += 1
            shared = (Decimal(start + 1) + Decimal(stop + 1)) / Decimal(2) / Decimal(n + 1)
            for i in range(start, stop + 1):
                out[keys[i]] = shared
            start = stop + 1
    return out


def expanding_era_splits(
    eras: Sequence[str], folds: int, embargo: int = TARGET_HORIZON_ERAS
) -> list[tuple[list[str], list[str]]]:
    """The verifier: era-wise splits that only ever test forward in time.

    An expanding window — the training block grows and the test block is the
    next slice of eras — because it ends at the size the final model is fitted
    on, unlike a sliding window. Never shuffle eras here: a shuffle leaks a
    later era's cross section into the training side, and the leak inflates
    every score downstream of it.

    Ordering alone is not enough. An era's target is a forward return that
    resolves :data:`TARGET_HORIZON_ERAS` eras later, so the last eras of an
    adjacent training block share most of their target window with the first
    test eras, and the search is scored partly on returns it trained on.
    ``embargo`` eras are therefore dropped from the end of every training
    block, leaving that gap before the test block; the test blocks themselves
    are unchanged. A fold whose training block the embargo empties is skipped.
    ``embargo`` counts positions in the sorted era list, so scale it when the
    eras passed in are a sample rather than consecutive weeks. ``embargo=0``
    gives the unpurged splits and is only honest when targets do not overlap.

    Returns ``folds`` ``(train_eras, test_eras)`` pairs, or fewer when there
    are too few eras to cut that many.
    """
    if embargo < 0:
        raise ValueError(f"embargo must be >= 0, got {embargo}")
    ordered = sorted(eras)
    n = len(ordered)
    if folds < 1 or n < folds + 1:
        return []
    block = n // (folds + 1)
    if block < 1:
        return []
    out = []
    for k in range(1, folds + 1):
        train = ordered[: max(0, block * k - embargo)]
        test = ordered[block * k: block * (k + 1)] if k < folds else ordered[block * k:]
        if train and test:
            out.append((train, test))
    return out


def score_eras(
    arch: Sequence[tuple[str, int]],
    panels: dict[str, Panel],
    targets: dict[str, Targets],
    eras: Iterable[str],
) -> list[Decimal]:
    """Per-era correlations for one architecture (eras it cannot score are skipped)."""
    out = []
    for era in sorted(eras):
        panel, target = panels.get(era), targets.get(era)
        if not panel or not target:
            continue
        corr = era_corr(architecture_ranking(panel, arch), target)
        if corr is not None:
            out.append(corr)
    return out


def mean(values: Sequence[Decimal]) -> Optional[Decimal]:
    """Arithmetic mean, None on empty — the aggregate the search maximises."""
    if not values:
        return None
    with localcontext(prec=PRECISION, rounding=ROUND_HALF_EVEN):
        return sum(values, Decimal(0)) / Decimal(len(values))


def search(
    generators: Sequence[tuple[str, int]],
    panels: dict[str, Panel],
    targets: dict[str, Targets],
    eras: Sequence[str],
    size: int = 8,
) -> list[tuple[str, int]]:
    """Greedy ensemble selection with replacement over the generator pool.

    Starts empty and repeatedly appends whichever generator most improves the
    mean era correlation of the fused architecture, up to ``size`` slots,
    stopping early when nothing improves it. Selection with replacement lets a
    strong factor be picked twice, which is how the fuser expresses a weight
    without ever fitting one.

    Pass only training eras. Ties break on ``(concept, sign)`` so the search is
    deterministic, and the empty architecture is returned when no generator
    helps at all — an honest "this pool has no signal here" rather than a
    best-of-noise pick. The bar the first pick must clear is a mean correlation
    above zero, not merely the best of a bad pool: an architecture that is
    anti-correlated with the target on the training eras is worse than
    submitting nothing, so it is never the seed.
    """
    pool = sorted(set(generators))
    chosen: list[tuple[str, int]] = []
    best = Decimal(0)
    for _ in range(max(0, size)):
        contender, contender_score = None, None
        for generator in pool:
            score = mean(score_eras(chosen + [generator], panels, targets, eras))
            if score is None:
                continue
            if contender_score is None or score > contender_score:
                contender, contender_score = generator, score
        if contender is None or contender_score <= best:
            break
        chosen.append(contender)
        best = contender_score
    return chosen


def cross_validate(
    generators: Sequence[tuple[str, int]],
    panels: dict[str, Panel],
    targets: dict[str, Targets],
    folds: int = 4,
    size: int = 8,
    embargo: int = TARGET_HORIZON_ERAS,
) -> list[tuple[list[tuple[str, int]], Optional[Decimal]]]:
    """Search on each training block, score the winner on the eras that follow.

    The honest estimate of what a searched architecture is worth: the search
    never sees the eras it is judged on, nor — through ``embargo``, see
    :func:`expanding_era_splits` — any era whose target window overlaps theirs.
    A pick that is strong in-sample and weak here is the search fitting era
    noise, which is the failure mode this whole module exists to catch. Returns
    one ``(architecture, oos_mean)`` per fold the embargo leaves standing.
    """
    out = []
    for train, test in expanding_era_splits(sorted(panels), folds, embargo=embargo):
        arch = search(generators, panels, targets, train, size=size)
        out.append((arch, mean(score_eras(arch, panels, targets, test)) if arch else None))
    return out


def pbo(performance: Sequence[Sequence[float]], blocks: int = 8) -> Optional[float]:
    """Probability of backtest overfitting (Bailey et al., CSCV).

    ``performance[i][j]`` is architecture ``i``'s score in era ``j``. The eras
    are cut into ``blocks`` contiguous chunks; for every way of splitting the
    chunks half in-sample and half out, the in-sample winner is looked up in
    the out-of-sample ranking. PBO is how often that winner lands in the bottom
    half out of sample — the rate at which "best on the backtest" means nothing.

    Sweep enough architectures and one of them tops the backtest on noise
    alone, so a single hold-out cannot tell selection skill from selection
    luck; this can, because it re-runs the selection across every partition.
    Read it as a gate, not a score: high PBO means ship nothing from this
    sweep. Returns None when there are too few architectures or eras.

    Float, deliberately — it needs a logit and it never becomes a fact.
    """
    rows = [list(map(float, row)) for row in performance]
    if len(rows) < 2 or blocks < 2 or blocks % 2:
        return None
    eras = len(rows[0])
    if any(len(row) != eras for row in rows) or eras < blocks:
        return None

    edges = [round(eras * k / blocks) for k in range(blocks + 1)]
    chunks = [list(range(edges[k], edges[k + 1])) for k in range(blocks)]
    if any(not chunk for chunk in chunks):
        return None

    logits = []
    for combo in itertools.combinations(range(blocks), blocks // 2):
        ins = [i for k in combo for i in chunks[k]]
        outs = [i for k in range(blocks) if k not in combo for i in chunks[k]]
        best = max(range(len(rows)), key=lambda i: (_slice_mean(rows[i], ins), -i))
        ranked = sorted(range(len(rows)), key=lambda i: (_slice_mean(rows[i], outs), -i))
        # Relative rank of the in-sample winner within the out-of-sample order,
        # mapped into (0,1) and logit-transformed as the paper prescribes.
        omega = (ranked.index(best) + 1) / (len(rows) + 1)
        logits.append(math.log(omega / (1 - omega)))
    if not logits:
        return None
    return sum(1 for lam in logits if lam <= 0) / len(logits)


def _slice_mean(row: Sequence[float], index: Sequence[int]) -> float:
    return sum(row[i] for i in index) / len(index) if index else 0.0


def gate_verdict(gate: Optional[float], threshold: float = 0.2) -> str:
    """Render a :func:`pbo` reading as ``"<value>   SHIP"`` or ``DO NOT SHIP``.

    Fails closed: :func:`pbo` returns None when it cannot judge — too few
    architectures or eras, or ragged rows because :func:`score_eras` skipped an
    unscorable era for some architectures and not others — and a sweep the gate
    could not judge does not ship.
    """
    if gate is None:
        return f"{'n/a':<5}   DO NOT SHIP"
    return f"{gate:.3f}   {'SHIP' if gate < threshold else 'DO NOT SHIP'}"


def to_config(arch: Sequence[tuple[str, int]]) -> dict:
    """The architecture as an Archon-style JSON config (layers of components).

    Declarative on purpose: an architecture that lives in a config file can be
    diffed, reviewed, committed next to the submission it produced, and rerun
    to the byte, which a recipe buried in code cannot.
    """
    return {
        "layers": [
            {
                "type": "generator",
                "factors": [{"concept": c, "sign": s} for c, s in arch],
            },
            {"type": "fuser", "method": "rank_mean"},
            {"type": "ranker", "method": "cross_sectional"},
        ]
    }


def from_config(config: dict) -> list[tuple[str, int]]:
    """Inverse of :func:`to_config` — the generator list from a stored config."""
    for layer in config.get("layers", []):
        if layer.get("type") == "generator":
            return [(f["concept"], int(f["sign"])) for f in layer.get("factors", [])]
    return []
