import json
import os

import numpy as np
import pandas as pd

SCORED_PATH = "data/processed/ledger_scored.parquet"
REPORT_PATH = "reports/sampling_benchmark.json"
RUNS = 1000
SAMPLE_SIZES = [100, 400, 1000, 5000]
HEADLINE_SIZE = 400
SEED = 2024
STRATA_SPLIT = [0.10, 0.20, 0.30, 0.40]  # share of the sample per amount quartile
TEST_COLS = ["flag_weekend", "flag_round_amount", "flag_split_invoice",
             "flag_dup_vendor", "flag_benford_vendor"]


def random_sample(rng, n_rows, size):
    return rng.choice(n_rows, size=size, replace=False)


def make_strata(amount):
    cuts = np.quantile(amount, [0.25, 0.5, 0.75])
    stratum = np.digitize(amount, cuts)
    return [np.flatnonzero(stratum == s) for s in range(4)]


def stratified_sample(rng, strata, size):
    parts = []
    for rows, share in zip(strata, STRATA_SPLIT):
        k = int(round(size * share))
        parts.append(rng.choice(rows, size=k, replace=False))
    return np.concatenate(parts)


def mus_sample(rng, cum_amount, size):
    total = cum_amount[-1]
    interval = total / size
    start = rng.uniform(0, interval)
    points = start + interval * np.arange(size)
    picks = np.searchsorted(cum_amount, points, side="left")
    return np.unique(np.clip(picks, 0, len(cum_amount) - 1))


def main():
    df = pd.read_parquet(SCORED_PATH)
    amount = df["amount"].to_numpy()
    is_fraud = df["is_fraud"].to_numpy().astype(bool)
    total_fraud = int(is_fraud.sum())
    n_rows = len(df)

    types = df["fraud_type"].astype("category")
    type_codes = types.cat.codes.to_numpy()
    n_cat = len(types.cat.categories)
    fraud_types = [t for t in types.cat.categories if t != "none"]

    strata = make_strata(amount)
    cum_amount = np.cumsum(amount)

    methods = {
        "random": lambda rng, size: random_sample(rng, n_rows, size),
        "stratified": lambda rng, size: stratified_sample(rng, strata, size),
        "monetary-unit": lambda rng, size: mus_sample(rng, cum_amount, size),
    }

    # Full-population testing: use the five detectors from Step 13
    tests = df[TEST_COLS].sum(axis=1) > 0
    full_recall = float((tests & is_fraud).sum() / total_fraud)

    rng = np.random.default_rng(SEED)
    results = {}
    print(f"\nFraud rows in ledger: {total_fraud:,} of {n_rows:,}")
    print(f"Simulating {RUNS} audits per method and size...\n")
    print(f"{'sample':>7s} {'method':14s} {'fraud rows examined':>20s} {'P(>=1 fraud row)':>18s}")

    for size in SAMPLE_SIZES:
        for name, draw in methods.items():
            examined = np.empty(RUNS)
            any_fraud = 0
            type_hits = np.zeros(n_cat)
            for r in range(RUNS):
                idx = draw(rng, size)
                fraud_in_sample = int(is_fraud[idx].sum())
                examined[r] = fraud_in_sample / total_fraud
                any_fraud += fraud_in_sample > 0
                type_hits += np.bincount(type_codes[idx], minlength=n_cat) > 0

            results[f"{name}_{size}"] = {
                "method": name,
                "sample_size": size,
                "fraud_examined_pct": round(float(examined.mean()) * 100, 3),
                "p_at_least_one_fraud_row": round(any_fraud / RUNS, 4),
                "p_type_seen": {
                    t: round(float(type_hits[list(types.cat.categories).index(t)] / RUNS), 4)
                    for t in fraud_types
                },
            }
            print(f"{size:>7,d} {name:14s} {examined.mean():>19.3%} {any_fraud / RUNS:>18.1%}")
        print()

    print(f"=== HEADLINE (sample of {HEADLINE_SIZE}) ===")
    for name in methods:
        pct = results[f"{name}_{HEADLINE_SIZE}"]["fraud_examined_pct"]
        print(f"{name:14s} sampling examined {pct:.3f}% of fraud rows")
    print(f"{'full population':14s} detectors caught {full_recall:.1%} of fraud rows")

    print(f"\nChance a sample of {HEADLINE_SIZE} contains at least one row of each fraud type:")
    print(f"{'fraud_type':20s} " + " ".join(f"{m:>14s}" for m in methods))
    for t in fraud_types:
        row = [results[f"{m}_{HEADLINE_SIZE}"]["p_type_seen"][t] for m in methods]
        print(f"{t:20s} " + " ".join(f"{p:>14.1%}" for p in row))

    results["full_population"] = {"recall": round(full_recall, 4)}
    os.makedirs("reports", exist_ok=True)
    with open(REPORT_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {REPORT_PATH}")


if __name__ == "__main__":
    main()