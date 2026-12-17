"""Architecture search: rank-space fusion, forward-only folds, and the PBO gate.

The tests that matter here are the negative ones. A search harness that always
returns an architecture is worthless — the whole point is that it declines to
pick when the pool is noise, refuses to train on eras it scores, and reports a
high PBO when a sweep's winner is a coin flip.
"""
from decimal import Decimal

import pytest

import finsignals.itas as itas
from finsignals import (
    TARGET_HORIZON_ERAS,
    architecture_ranking,
    candidate,
    cross_validate,
    era_corr,
    expanding_era_splits,
    from_config,
    fuse,
    gate_verdict,
    pbo,
    rank_signal,
    score_eras,
    search,
    to_config,
)

MOM = "finsignals:momentum_252d"
VOL = "finsignals:volatility_63d"
NOISE = "finsignals:skew_63d"


def panel(**rows: dict[str, str]) -> dict[str, dict[str, Decimal]]:
    return {t: {c: Decimal(v) for c, v in f.items()} for t, f in rows.items()}


def linear_world(n_eras: int = 12, n_tickers: int = 8):
    """A world where MOM predicts the target exactly and NOISE alternates sign.

    NOISE is not random: it flips direction every era, so it is useless on
    average while being locally perfect — exactly the trap a greedy search run
    on one split would fall into.
    """
    panels, targets = {}, {}
    for e in range(n_eras):
        era = f"2026-01-{e + 1:02d}"
        flip = 1 if e % 2 == 0 else -1
        panels[era] = {
            f"T{i} US": {
                MOM: Decimal(i),
                VOL: Decimal(n_tickers - i),
                NOISE: Decimal(i * flip),
            }
            for i in range(n_tickers)
        }
        targets[era] = {f"T{i} US": Decimal(i) for i in range(n_tickers)}
    return panels, targets


def test_candidate_ranks_in_unit_interval_and_respects_sign():
    p = panel(**{"AAA US": {MOM: "1"}, "BBB US": {MOM: "2"}, "CCC US": {MOM: "3"}})
    up = candidate(p, MOM, 1)
    assert up == {"AAA US": Decimal("0.25"), "BBB US": Decimal("0.5"),
                  "CCC US": Decimal("0.75")}
    # sign -1 reverses the order, and never leaves (0,1)
    assert candidate(p, MOM, -1) == {"CCC US": Decimal("0.25"), "BBB US": Decimal("0.5"),
                                     "AAA US": Decimal("0.75")}


def test_candidate_drops_tickers_missing_the_concept():
    p = panel(**{"AAA US": {MOM: "1"}, "BBB US": {VOL: "2"}})
    assert set(candidate(p, MOM, 1)) == {"AAA US"}
    assert candidate(p, "finsignals:absent", 1) == {}


def test_ties_share_a_rank_instead_of_borrowing_ticker_order():
    p = panel(**{"AAA US": {MOM: "5"}, "BBB US": {MOM: "5"}, "CCC US": {MOM: "9"}})
    ranked = candidate(p, MOM, 1)
    assert ranked["AAA US"] == ranked["BBB US"]        # tied input, tied output
    assert ranked["CCC US"] > ranked["AAA US"]
    assert all(Decimal(0) < v < Decimal(1) for v in ranked.values())


def test_a_factor_paired_with_its_own_inverse_carries_nothing():
    """The defect real data exposed: this scored a perfect correlation.

    ``+1`` and ``-1`` on one factor are mirror images, so fusing them is a flat
    line — no ordering, no information. Splitting tied ranks on ticker made both
    halves carry the same alphabetical order, which survived the fusion and read
    to the critic as signal. Greedy then picked the pair as its best
    architecture on live Numerai Crypto data.
    """
    p = panel(**{f"T{i} US": {MOM: str(i)} for i in range(6)})
    flat = fuse([candidate(p, MOM, 1), candidate(p, MOM, -1)])
    assert len(set(flat.values())) == 1, flat
    target = {f"T{i} US": Decimal(i * i) for i in range(6)}
    assert era_corr(flat, target) is None


def test_search_refuses_the_degenerate_pair():
    panels, targets = linear_world()
    # MOM +1 is perfect here, so the only way the mirror pair wins is if the
    # critic is still crediting tie-break order.
    arch = search([(MOM, 1), (MOM, -1)], panels, targets, sorted(panels), size=2)
    assert (MOM, -1) not in arch


def test_fuse_is_a_mean_and_neutralises_missing_coverage():
    a = {"AAA US": Decimal("0.25"), "BBB US": Decimal("0.75")}
    b = {"AAA US": Decimal("0.75"), "BBB US": Decimal("0.25")}
    assert fuse([a, b]) == {"AAA US": Decimal("0.5"), "BBB US": Decimal("0.5")}
    # CCC is absent from both, so it lands on the neutral 1/2
    c = {"CCC US": Decimal("0.5")}
    assert fuse([a, c])["CCC US"] == Decimal("0.5")
    assert fuse([]) == {}


def test_fuse_order_independent():
    a = {"AAA US": Decimal("0.25")}
    b = {"AAA US": Decimal("0.75")}
    assert fuse([a, b]) == fuse([b, a])


def test_era_corr_is_monotone_invariant_and_signed():
    signal = {"AAA US": Decimal("1"), "BBB US": Decimal("2"), "CCC US": Decimal("3")}
    target = {"AAA US": Decimal("10"), "BBB US": Decimal("20"), "CCC US": Decimal("30")}
    assert era_corr(signal, target) == Decimal(1)
    # only the order matters: any monotone rescale of the signal scores the same
    squared = {t: v ** 3 for t, v in signal.items()}
    assert era_corr(squared, target) == Decimal(1)
    reversed_signal = {"AAA US": Decimal("3"), "BBB US": Decimal("2"), "CCC US": Decimal("1")}
    assert era_corr(reversed_signal, target) == Decimal(-1)


def test_era_corr_none_when_undecidable():
    target = {"AAA US": Decimal("1"), "BBB US": Decimal("2"), "CCC US": Decimal("3")}
    assert era_corr({"AAA US": Decimal("1")}, target) is None       # too few shared
    assert era_corr({}, {}) is None


def test_expanding_splits_never_look_ahead():
    eras = [f"2026-01-{i:02d}" for i in range(1, 13)]
    splits = expanding_era_splits(eras, folds=3, embargo=0)
    assert len(splits) == 3
    for train, test in splits:
        assert max(train) < min(test)          # strictly forward, no overlap
    # the window expands rather than slides, and the last fold reaches the end
    assert [len(train) for train, _ in splits] == [3, 6, 9]
    assert splits[-1][1][-1] == eras[-1]


def test_embargo_zero_reproduces_the_unpurged_splits():
    eras = [f"2026-01-{i:02d}" for i in range(1, 13)]
    assert expanding_era_splits(eras, folds=3, embargo=0) == [
        (eras[:3], eras[3:6]),
        (eras[:6], eras[6:9]),
        (eras[:9], eras[9:]),
    ]


def weeks(n: int) -> list[str]:
    return [f"e{i:04d}" for i in range(n)]


@pytest.mark.parametrize("embargo", [1, 4, TARGET_HORIZON_ERAS])
def test_embargo_leaves_a_gap_between_train_and_test(embargo):
    """No training era may share a target window with an era it is scored on.

    The last training era and the first test era must sit more than
    ``embargo`` positions apart, while the test blocks stay exactly the ones the
    unpurged splits would score.
    """
    eras = weeks(100)
    purged = expanding_era_splits(eras, folds=4, embargo=embargo)
    plain = expanding_era_splits(eras, folds=4, embargo=0)
    assert purged
    for train, test in purged:
        gap = eras.index(min(test)) - eras.index(max(train)) - 1
        assert gap >= embargo
    assert [test for _, test in purged] == [test for _, test in plain][-len(purged):]


def test_default_embargo_is_the_target_horizon():
    assert TARGET_HORIZON_ERAS == 12  # 60D2L, the scored target, in weekly eras
    eras = weeks(100)
    assert expanding_era_splits(eras, folds=4) == expanding_era_splits(
        eras, folds=4, embargo=TARGET_HORIZON_ERAS
    )
    for train, test in expanding_era_splits(eras, folds=4):
        assert eras.index(min(test)) - eras.index(max(train)) > TARGET_HORIZON_ERAS


def test_embargo_skips_folds_it_empties():
    eras = weeks(12)  # block of 3: training blocks of 3, 6, 9 before the embargo
    splits = expanding_era_splits(eras, folds=3, embargo=4)
    assert [len(train) for train, _ in splits] == [2, 5]
    assert all(train for train, _ in splits)
    assert expanding_era_splits(eras, folds=3, embargo=9) == []


def test_negative_embargo_is_refused():
    with pytest.raises(ValueError):
        expanding_era_splits(weeks(12), folds=3, embargo=-1)


def test_expanding_splits_degrade_gracefully():
    assert expanding_era_splits(["a", "b"], folds=5) == []
    assert expanding_era_splits([], folds=1) == []


def test_search_finds_the_predictive_factor_and_rejects_the_inverted_one():
    panels, targets = linear_world()
    eras = sorted(panels)
    pool = [(MOM, 1), (MOM, -1), (VOL, 1), (VOL, -1)]
    arch = search(pool, panels, targets, eras, size=3)
    assert arch, "a pool containing a perfect factor must yield an architecture"
    # MOM tracks the target and VOL is its mirror image, so both correct
    # directions are acceptable picks; the inverted ones never are.
    assert set(arch) <= {(MOM, 1), (VOL, -1)}
    assert mean_of(score_eras(arch, panels, targets, eras)) == Decimal(1)


def test_search_returns_empty_when_no_generator_helps():
    panels, targets = linear_world(n_eras=4, n_tickers=6)
    # A pool of one perfectly wrong generator: greedy must decline, not settle.
    assert search([(MOM, -1)], panels, targets, sorted(panels), size=3) == []


def test_search_is_deterministic_and_respects_size():
    panels, targets = linear_world()
    pool = [(MOM, 1), (VOL, -1), (NOISE, 1), (NOISE, -1)]
    first = search(pool, panels, targets, sorted(panels), size=2)
    assert first == search(list(reversed(pool)), panels, targets, sorted(panels), size=2)
    assert len(first) <= 2


def test_cross_validate_scores_only_on_unseen_eras():
    panels, targets = linear_world(n_eras=12)
    folds = cross_validate([(MOM, 1), (NOISE, 1)], panels, targets, folds=3, size=2, embargo=0)
    assert len(folds) == 3
    for arch, oos in folds:
        assert arch and oos is not None
        assert oos == Decimal(1)  # MOM generalises; the alternating NOISE cannot


@pytest.mark.parametrize("embargo", [None, 0, 4])
def test_cross_validate_searches_only_embargoed_training_blocks(monkeypatch, embargo):
    panels, targets = linear_world(n_eras=28)  # long enough for the default embargo
    seen = []

    def spy(generators, panels, targets, eras, size=8):
        seen.append(list(eras))
        return [(MOM, 1)]

    monkeypatch.setattr(itas, "search", spy)
    kwargs = {} if embargo is None else {"embargo": embargo}
    folds = cross_validate([(MOM, 1)], panels, targets, folds=3, size=2, **kwargs)
    expected = expanding_era_splits(
        sorted(panels), 3, embargo=TARGET_HORIZON_ERAS if embargo is None else embargo
    )
    assert seen and seen == [train for train, _ in expected]
    assert len(folds) == len(expected)


def test_cross_validate_default_declines_a_history_shorter_than_the_horizon():
    panels, targets = linear_world(n_eras=12)
    assert cross_validate([(MOM, 1), (NOISE, 1)], panels, targets, folds=3, size=2) == []


def test_architecture_ranking_composes_into_the_submission_path():
    panels, _ = linear_world(n_eras=1, n_tickers=4)
    era = sorted(panels)[0]
    scores = architecture_ranking(panels[era], [(MOM, 1)])
    ranked = rank_signal(scores)
    assert len(ranked) == 4
    assert all(Decimal(0) < s < Decimal(1) for s in ranked.values())


def test_config_round_trip_is_declarative_and_lossless():
    arch = [(MOM, 1), (VOL, -1), (MOM, 1)]
    config = to_config(arch)
    assert config["layers"][0]["type"] == "generator"
    assert config["layers"][1] == {"type": "fuser", "method": "rank_mean"}
    assert from_config(config) == arch
    assert from_config({}) == []


def test_pbo_is_high_when_each_winner_is_tuned_to_its_own_stretch():
    # Architecture i works only during block i and fails everywhere else — the
    # textbook overfit. Whichever one tops an in-sample partition is, by
    # construction, one whose good stretch is missing from the out-of-sample
    # half, so it lands in the bottom of that ranking every time.
    blocks, span = 4, 4
    rows = [
        [1.0 if j // span == i else -1.0 for j in range(blocks * span)]
        for i in range(blocks)
    ]
    value = pbo(rows, blocks=blocks)
    assert value is not None and value > 0.5


def test_pbo_is_low_when_one_architecture_is_genuinely_better():
    eras = 16
    strong = [1.0] * eras
    weak = [[0.0 + 0.01 * i] * eras for i in range(5)]
    value = pbo([strong] + weak, blocks=4)
    assert value == 0.0


def test_pbo_declines_on_degenerate_input():
    assert pbo([[1.0] * 8], blocks=4) is None            # a single architecture
    assert pbo([[1.0] * 8, [0.0] * 8], blocks=3) is None  # odd block count
    assert pbo([[1.0] * 2, [0.0] * 2], blocks=4) is None  # fewer eras than blocks
    assert pbo([[1.0] * 8, [0.0] * 7], blocks=4) is None  # ragged rows


def mean_of(values):
    return sum(values, Decimal(0)) / Decimal(len(values)) if values else None


def test_gate_verdict_fails_closed_when_pbo_cannot_judge():
    # score_eras skips unscorable eras, so rows can come back ragged and pbo
    # then returns None; the verdict must print, and must not ship.
    ragged = pbo([[1.0] * 8, [0.0] * 7], blocks=4)
    assert ragged is None
    assert gate_verdict(ragged) == "n/a     DO NOT SHIP"
    assert gate_verdict(0.0) == "0.000   SHIP"
    assert gate_verdict(0.657) == "0.657   DO NOT SHIP"
    assert gate_verdict(0.2) == "0.200   DO NOT SHIP"
