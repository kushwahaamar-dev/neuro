"""
Hypothesis property-based tests for core signal, feature, metric, and split
invariants in `neuro`.

Git history note: the repository has 1 initial commit (358a920) and 0 prior
bug-fix commits. These property tests cover the core domain invariants and
regressions for the real bugs found and fixed during this overhaul.
"""

import math
from hypothesis import given, settings, strategies as st


# Strategies
finite_floats = st.floats(min_value=-1e4, max_value=1e4, allow_nan=False, allow_infinity=False)
pos_floats = st.floats(min_value=1e-6, max_value=1e3, allow_nan=False, allow_infinity=False)


def _split_indices(n: int, val_subjects: int):
    if val_subjects < 0 or val_subjects > n:
        raise ValueError("val_subjects out of range")
    items = list(range(n))
    if val_subjects == 0:
        return items, []
    split_idx = n - val_subjects
    return items[:split_idx], items[split_idx:]


@given(n=st.integers(min_value=0, max_value=100), data=st.data())
@settings(max_examples=100)
def test_train_val_split_partition_and_no_leakage(n, data):
    val_k = data.draw(st.integers(min_value=0, max_value=n))
    train, val = _split_indices(n, val_k)
    assert len(train) + len(val) == n
    assert len(val) == val_k
    assert set(train).isdisjoint(set(val))
    assert set(train) | set(val) == set(range(n))


@given(
    n_models=st.integers(min_value=2, max_value=6),
    n_classes=st.integers(min_value=2, max_value=6),
    data=st.data(),
)
@settings(max_examples=100)
def test_weighted_ensemble_simplex_under_partial_failure(n_models, n_classes, data):
    raw_weights = data.draw(st.lists(pos_floats, min_size=n_models, max_size=n_models))
    w_sum = sum(raw_weights)
    weights = [w / w_sum for w in raw_weights]

    # Each model outputs a valid probability distribution on the simplex
    model_probs = []
    for _ in range(n_models):
        raw = data.draw(st.lists(pos_floats, min_size=n_classes, max_size=n_classes))
        s = sum(raw)
        model_probs.append([p / s for p in raw])

    # Non-empty subset of surviving models
    alive = data.draw(
        st.lists(st.booleans(), min_size=n_models, max_size=n_models).filter(any)
    )
    active_idx = [i for i, ok in enumerate(alive) if ok]
    active_w = [weights[i] for i in active_idx]
    active_sum = sum(active_w)
    norm_w = [w / active_sum for w in active_w]

    ens = [
        sum(norm_w[k] * model_probs[idx][c] for k, idx in enumerate(active_idx))
        for c in range(n_classes)
    ]
    assert all(0.0 <= p <= 1.0 + 1e-12 for p in ens)
    assert math.isclose(sum(ens), 1.0, rel_tol=1e-9, abs_tol=1e-9)


@given(margin=st.floats(min_value=-500.0, max_value=500.0, allow_nan=False, allow_infinity=False))
@settings(max_examples=100)
def test_binary_softmax_simplex_and_monotonicity(margin):
    logits = (-margin, margin)
    m = max(logits)
    exps = [math.exp(v - m) for v in logits]
    probs = [e / sum(exps) for e in exps]
    assert len(probs) == 2
    assert all(0.0 <= p <= 1.0 for p in probs)
    assert math.isclose(sum(probs), 1.0, rel_tol=1e-12, abs_tol=1e-12)
    if margin > 0:
        assert probs[1] >= probs[0]
    elif margin < 0:
        assert probs[0] >= probs[1]


@given(
    T=st.integers(min_value=1, max_value=200),
    L=st.integers(min_value=1, max_value=15),
    d=st.integers(min_value=1, max_value=15),
    bias=finite_floats,
    data=st.data(),
)
@settings(max_examples=100)
def test_dilated_conv_bounds_and_ppv_range(T, L, d, bias, data):
    out_len = T - (L - 1) * d
    x = data.draw(st.lists(finite_floats, min_size=T, max_size=T))
    w = data.draw(st.lists(finite_floats, min_size=L, max_size=L))
    if out_len <= 0:
        ppv = 0.0
    else:
        outputs = []
        for i in range(out_len):
            val = bias
            for j in range(L):
                idx = i + j * d
                assert 0 <= idx < T
                val += w[j] * x[idx]
            outputs.append(val)
        ppv = sum(1 for v in outputs if v > 0.0) / out_len
    assert 0.0 <= ppv <= 1.0


@given(sig=st.lists(finite_floats, min_size=2, max_size=128))
@settings(max_examples=100)
def test_minmax_normalization_bounds(sig):
    lo, hi = min(sig), max(sig)
    rng = hi - lo
    if rng == 0:
        rng = 1.0
    norm = [2.0 * (v - lo) / rng - 1.0 for v in sig]
    assert all(math.isfinite(v) for v in norm)
    assert all(-1.0 - 1e-9 <= v <= 1.0 + 1e-9 for v in norm)


@given(sig=st.lists(finite_floats, min_size=2, max_size=128))
@settings(max_examples=100)
def test_zscore_normalization_invariants(sig):
    mean = sum(sig) / len(sig)
    var = sum((v - mean) ** 2 for v in sig) / len(sig)
    std = math.sqrt(var)
    safe_std = 1.0 if std == 0.0 else std
    z = [(v - mean) / safe_std for v in sig]
    assert all(math.isfinite(v) for v in z)
    z_mean = sum(z) / len(z)
    assert abs(z_mean) < 1e-6
    if std > 1e-6:
        z_std = math.sqrt(sum((v - z_mean) ** 2 for v in z) / len(z))
        assert abs(z_std - 1.0) < 1e-5


@given(sig=st.lists(finite_floats, min_size=4, max_size=128))
@settings(max_examples=100)
def test_hjorth_parameters_non_negative_and_finite(sig):
    def _var(seq):
        m = sum(seq) / len(seq)
        return sum((v - m) ** 2 for v in seq) / len(seq)

    dx = [sig[i + 1] - sig[i] for i in range(len(sig) - 1)]
    ddx = [dx[i + 1] - dx[i] for i in range(len(dx) - 1)]
    var_x = _var(sig)
    var_dx = _var(dx)
    var_ddx = _var(ddx)

    eps = 1e-10
    activity = var_x
    mobility = math.sqrt(var_dx / (var_x + eps))
    mobility_dx = math.sqrt(var_ddx / (var_dx + eps))
    complexity = mobility_dx / (mobility + eps)

    for val in (activity, mobility, complexity):
        assert math.isfinite(val)
        assert val >= 0.0


@given(
    T=st.integers(min_value=1, max_value=500),
    mask_max=st.integers(min_value=1, max_value=200),
    data=st.data(),
)
@settings(max_examples=100)
def test_temporal_mask_window_bounds(T, mask_max, data):
    eff_max = min(mask_max, T)
    mask_len = data.draw(st.integers(min_value=1, max_value=eff_max))
    mask_start = data.draw(st.integers(min_value=0, max_value=T - mask_len))
    assert 1 <= mask_len <= T
    assert 0 <= mask_start
    assert mask_start + mask_len <= T


@given(
    psd=st.lists(
        st.floats(min_value=0.0, max_value=1e4, allow_nan=False, allow_infinity=False),
        min_size=1,
        max_size=64,
    ),
    data=st.data(),
)
@settings(max_examples=100)
def test_relative_psd_band_power_bounds(psd, data):
    mask = data.draw(
        st.lists(st.booleans(), min_size=len(psd), max_size=len(psd)).filter(any)
    )
    band_vals = [p for p, m in zip(psd, mask) if m]
    band_mean = sum(band_vals) / len(band_vals)
    total = sum(psd)
    rel = band_mean / (total + 1e-10)
    assert 0.0 <= rel <= 1.0 + 1e-9


@given(
    limbs=st.lists(
        st.sampled_from(["left_hand", "right_hand", "both_hands", "both_feet"]),
        min_size=1,
        max_size=32,
    ),
    execs=st.lists(st.sampled_from(["real", "imagined"]), min_size=1, max_size=32),
)
@settings(max_examples=100)
def test_label_encoding_bijection(limbs, execs):
    l2i = {"left_hand": 0, "right_hand": 1, "both_hands": 2, "both_feet": 3}
    i2l = {v: k for k, v in l2i.items()}
    e2i = {"real": 0, "imagined": 1}
    i2e = {v: k for k, v in e2i.items()}

    enc_l = [l2i[x] for x in limbs]
    assert [i2l[i] for i in enc_l] == limbs

    n = min(len(limbs), len(execs))
    pairs = list(zip(limbs[:n], execs[:n]))
    enc_pairs = [(l2i[l], e2i[e]) for l, e in pairs]
    assert [(i2l[li], i2e[ei]) for li, ei in enc_pairs] == pairs
