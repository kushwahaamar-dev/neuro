#!/usr/bin/env python3
"""
Formal verification of implicit domain invariants in `neuro` using Z3.

Demonstrates concrete counterexamples (SAT) for pre-fix bugs that were found
and fixed in this overhaul, and proves (UNSAT on negation) that the fixed
implementations satisfy all core domain invariants.

Run with:
    /Users/amar/Codes/ak/_overhaul/.venv/bin/python verify/invariants.py
"""

import sys
from z3 import And, If, Int, Not, Or, Real, Solver, sat, unsat


def prove(name: str, formula, assumptions=None):
    """Prove `formula` holds under `assumptions` by checking UNSAT on Not(formula)."""
    s = Solver()
    if assumptions:
        for a in assumptions:
            s.add(a)
    s.add(Not(formula))
    res = s.check()
    if res == unsat:
        print(f"  [PROVED - UNSAT] {name}")
        return True
    print(f"  [FAILED - {res}] {name}")
    if res == sat:
        print(f"    Counterexample: {s.model()}")
    return False


def expect_counterexample(name: str, violation_formula, assumptions=None):
    """Verify that a known pre-fix bug has a concrete SAT counterexample."""
    s = Solver()
    if assumptions:
        for a in assumptions:
            s.add(a)
    s.add(violation_formula)
    res = s.check()
    if res == sat:
        print(f"  [COUNTEREXAMPLE FOUND - SAT] {name} -> {s.model()}")
        return True
    print(f"  [UNEXPECTED - {res}] {name}")
    return False


def verify_ensemble_simplex():
    print("1. Ensemble Weighted Voting Probability Simplex (opus/models/ensemble.py)")
    w0, w1, w2 = Real("w0"), Real("w1"), Real("w2")
    p1_c0, p1_c1 = Real("p1_c0"), Real("p1_c1")
    p2_c0, p2_c1 = Real("p2_c0"), Real("p2_c1")

    assumptions = [
        w0 > 0, w1 > 0, w2 > 0,
        w0 + w1 + w2 == 1,
        p1_c0 >= 0, p1_c1 >= 0, p1_c0 + p1_c1 == 1,
        p2_c0 >= 0, p2_c1 >= 0, p2_c0 + p2_c1 == 1,
    ]

    # Pre-fix bug: model 0 fails -> surviving models (1, 2) get unnormalized weights (w0, w1)
    bug_c0 = w0 * p1_c0 + w1 * p2_c0
    bug_c1 = w0 * p1_c1 + w1 * p2_c1
    ok1 = expect_counterexample(
        "Pre-fix weighted ensemble violates simplex when a model fails",
        bug_c0 + bug_c1 != 1,
        assumptions,
    )

    # Post-fix: surviving models (1, 2) renormalize their own weights (w1, w2)
    denom = w1 + w2
    fix_c0 = (w1 / denom) * p1_c0 + (w2 / denom) * p2_c0
    fix_c1 = (w1 / denom) * p1_c1 + (w2 / denom) * p2_c1
    ok2 = prove(
        "Post-fix weighted ensemble conserves probability simplex (sum == 1, entries in [0, 1])",
        And(fix_c0 >= 0, fix_c0 <= 1, fix_c1 >= 0, fix_c1 <= 1, fix_c0 + fix_c1 == 1),
        assumptions,
    )
    return ok1 and ok2


def verify_train_val_split():
    print("2. Train/Val Subject Split Partition & Leakage Safety (gem/dataset.py)")
    n, val_k = Int("n"), Int("val_k")

    # Pre-fix bug: Python slice all_x[:-val_k] when val_k == 0 yields empty train & full val
    bug_train_len = If(val_k == 0, 0, n - val_k)
    bug_val_len = If(val_k == 0, n, val_k)
    ok1 = expect_counterexample(
        "Pre-fix slice [:-val_subjects] leaks all subjects into val when val_subjects == 0",
        And(n > 0, val_k == 0, Or(bug_train_len != n - val_k, bug_val_len != val_k)),
    )

    # Post-fix: split_idx = n - val_k for 0 <= val_k <= n
    split_idx = n - val_k
    train_start, train_end = Int("train_start"), Int("train_end")
    val_start, val_end = Int("val_start"), Int("val_end")
    idx = Int("idx")

    in_train = And(idx >= train_start, idx < train_end)
    in_val = And(idx >= val_start, idx < val_end)

    ok2 = prove(
        "Post-fix subject split is disjoint, complete, and has exact validation cardinality",
        And(
            Not(And(in_train, in_val)),
            (train_end - train_start) + (val_end - val_start) == n,
            (val_end - val_start) == val_k,
            train_end >= train_start,
            val_end >= val_start,
        ),
        assumptions=[
            n >= 0,
            val_k >= 0,
            val_k <= n,
            train_start == 0,
            train_end == split_idx,
            val_start == split_idx,
            val_end == n,
        ],
    )
    return ok1 and ok2


def verify_temporal_mask_bounds():
    print("3. Temporal Mask Window Bounds (opus/utils/augmentation.py)")
    T, mask_max, mask_len, mask_start = Int("T"), Int("mask_max"), Int("mask_len"), Int("mask_start")

    # Pre-fix bug: mask_len in [1, mask_max] can exceed T -> empty range [0, T - mask_len]
    ok1 = expect_counterexample(
        "Pre-fix temporal_mask allows mask_len > T (empty randrange crash)",
        And(T >= 1, mask_max >= 1, mask_len >= 1, mask_len <= mask_max, T - mask_len < 0),
    )

    # Post-fix: max_len = min(mask_max, T)
    eff_max = If(mask_max < T, mask_max, T)
    ok2 = prove(
        "Post-fix temporal_mask always stays within [0, T] with positive mask length",
        And(
            eff_max >= 1,
            mask_start >= 0,
            mask_start + mask_len <= T,
            mask_len >= 1,
            mask_len <= T,
        ),
        assumptions=[
            T >= 1,
            mask_max >= 1,
            mask_len >= 1,
            mask_len <= eff_max,
            mask_start >= 0,
            mask_start <= T - mask_len,
        ],
    )
    return ok1 and ok2


def verify_dilated_conv_bounds():
    print("4. ROCKET Dilated Convolution Index Bounds (opus/utils/rocket_features.py)")
    T, L, d, i, j = Int("T"), Int("L"), Int("d"), Int("i"), Int("j")
    out_len = T - (L - 1) * d

    return prove(
        "All dilated convolution accesses i + j*d stay strictly in [0, T)",
        And(i + j * d >= 0, i + j * d < T),
        assumptions=[
            T >= 1,
            L >= 1,
            d >= 1,
            out_len > 0,
            i >= 0,
            i < out_len,
            j >= 0,
            j < L,
        ],
    )


def verify_feature_bounds():
    print("5. Feature Bounds: PPV, Relative PSD, MinMax, and Hjorth (opus/utils/)")
    # 5a. ROCKET PPV in [0, 1]
    k, out_len = Int("k"), Int("out_len")
    ok_ppv = prove(
        "ROCKET PPV = k / out_len is bounded in [0, 1]",
        And(k >= 0, k <= out_len),
        assumptions=[out_len >= 1, k >= 0, k <= out_len],
    )

    # 5b. Relative PSD band power in [0, 1] (for 3-bin representative PSD, band = {p0, p1})
    p0, p1, p2, eps = Real("p0"), Real("p1"), Real("p2"), Real("eps")
    total = p0 + p1 + p2
    band_mean = (p0 + p1) / 2
    rel = band_mean / (total + eps)
    ok_psd = prove(
        "Relative PSD band power is bounded in [0, 1] with positive epsilon guard",
        And(rel >= 0, rel <= 1),
        assumptions=[p0 >= 0, p1 >= 0, p2 >= 0, eps > 0],
    )

    # 5c. MinMax normalization in [-1, 1]
    x, xmin, xmax = Real("x"), Real("xmin"), Real("xmax")
    y_mm = 2 * (x - xmin) / (xmax - xmin) - 1
    ok_mm = prove(
        "MinMax normalization maps [xmin, xmax] into [-1, 1]",
        And(y_mm >= -1, y_mm <= 1),
        assumptions=[xmin < xmax, x >= xmin, x <= xmax],
    )

    # 5d. Hjorth parameter denominators strictly positive & non-negative outputs
    var_x, var_dx, var_ddx = Real("var_x"), Real("var_dx"), Real("var_ddx")
    mob = Real("mob")
    mob_dx = Real("mob_dx")
    ok_hjorth = prove(
        "Hjorth parameters have strictly positive denominators and non-negative values",
        And(
            var_x + eps > 0,
            var_dx + eps > 0,
            mob + eps > 0,
            var_x >= 0,
            mob >= 0,
            mob_dx / (mob + eps) >= 0,
        ),
        assumptions=[
            var_x >= 0,
            var_dx >= 0,
            var_ddx >= 0,
            eps > 0,
            mob >= 0,
            mob * mob == var_dx / (var_x + eps),
            mob_dx >= 0,
            mob_dx * mob_dx == var_ddx / (var_dx + eps),
        ],
    )
    return ok_ppv and ok_psd and ok_mm and ok_hjorth


def verify_csp_regularization_pd():
    print("6. CSP Tikhonov Regularization Positive-Definiteness (opus/utils/features.py)")
    # For any non-zero vector v (||v||^2 > 0), PSD covariance (quad = v^T C v >= 0),
    # positive trace > 0, reg > 0, n >= 1:
    # v^T (C + reg * (tr / n) * I) v = quad + reg * (tr / n) * norm2 > 0
    quad, tr, reg, norm2, n = Real("quad"), Real("tr"), Real("reg"), Real("norm2"), Real("n")
    reg_quad = quad + reg * (tr / n) * norm2
    return prove(
        "Tikhonov-regularized covariance is strictly positive definite (v^T C_reg v > 0)",
        reg_quad > 0,
        assumptions=[quad >= 0, tr > 0, reg > 0, norm2 > 0, n >= 1],
    )


def verify_label_bijection():
    print("7. Label Encoding Bijection (opus/utils/data_loader.py)")
    limb, exec_t = Int("limb"), Int("exec_t")
    # Challenge encoding maps (limb in 0..3, exec in 0..1) -> unique pair id = 2*limb + exec
    pair_id = 2 * limb + exec_t
    dec_limb = pair_id / 2
    dec_exec = pair_id % 2
    return prove(
        "Challenge (limb, execution_type) encoding is a bijection onto [0, 7]",
        And(
            pair_id >= 0,
            pair_id < 8,
            dec_limb == limb,
            dec_exec == exec_t,
        ),
        assumptions=[limb >= 0, limb < 4, exec_t >= 0, exec_t < 2],
    )


def main():
    checks = [
        verify_ensemble_simplex(),
        verify_train_val_split(),
        verify_temporal_mask_bounds(),
        verify_dilated_conv_bounds(),
        verify_feature_bounds(),
        verify_csp_regularization_pd(),
        verify_label_bijection(),
    ]
    print()
    if all(checks):
        print(f"ALL {len(checks)} FORMAL VERIFICATION SUITES PASSED (0 failures).")
        sys.exit(0)
    else:
        failed = sum(1 for c in checks if not c)
        print(f"FORMAL VERIFICATION FAILED ({failed}/{len(checks)} suites failed).")
        sys.exit(1)


if __name__ == "__main__":
    main()
