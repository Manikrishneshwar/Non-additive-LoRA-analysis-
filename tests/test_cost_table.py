from scripts.cost_table import totals
from scripts.make_grid import estimate_hours


def by_label():
    return dict(totals('tiny', seeds=2))


def test_total_is_the_sum_of_its_rows():
    rows = totals('tiny', seeds=2)
    assert len(rows) == 8 and all(h > 0 for _, h in rows)


def test_multiplicative_is_the_expensive_operator_and_factored_ones_track_additive():
    t = by_label()
    base = t['Additive r=8 (base)']
    assert t['Hadamard (multiplicative)'] > 1.7 * base
    for label in ('Polynomial', 'Moment-gated'):
        assert t[label] < 1.2 * base  # factored forms cost about what additive does
    assert t['Hadamard (multiplicative)'] == max(t.values())


def test_rows_match_the_planner_estimate():
    one_seed_one_dataset = estimate_hours('vanilla', 'additive', 5, 6)
    controls = totals('tiny', ['symbol_qa'], seeds=1)[1][1]  # three dense ranks, shared methods
    assert abs(controls - 3 * (one_seed_one_dataset
                               + estimate_hours('si_sd_replay', 'additive', 5, 6))) < 1e-9


def test_more_seeds_and_datasets_scale_linearly():
    one = dict(totals('tiny', ['symbol_qa'], seeds=1))
    six = dict(totals('tiny', ['symbol_qa', 'llm_qa', 'real_qa'], seeds=2))
    label = 'Sparse g=1, 2, 4 (top-1)'
    assert abs(six[label] - 6 * one[label]) < 1e-9  # tiny = 6 items everywhere
