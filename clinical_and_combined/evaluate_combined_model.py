"""Reference implementation for the clinical benchmark, combined L2-regularized logistic
regression model (Equation 3), and patient-level diagnostic evaluation described in the
Cervi-LVSI manuscript.

Input CSV requirements (one row per patient):
  cohort            : Cohort identifier (e.g., TC, IVC, EVC1, EVC2, EVC3, PVC)
  lvsi              : Binary pathological LVSI label (0 or 1)
  cervi_lvsi_prob   : Patient-level Cervi-LVSI predicted probability in [0, 1]
  figo_stage_group  : Ordinal FIGO stage group (0=IA1-IB3, 1=IIA1-IIA2, 2=IIB, 3=III-IV)
  scc_preop_binary  : Binary preoperative SCC-Ag (>1.5 ng/mL -> 1, <=1.5 ng/mL -> 0)

No patient-identifying information or institutional clinical files are included in this repository.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def auc_ci_bootstrap(y_true, y_prob, n_boot=1000, seed=2026):
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    auc = float(roc_auc_score(y_true, y_prob))
    rng = np.random.default_rng(seed)
    n = len(y_true)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        boots.append(float(roc_auc_score(yt, y_prob[idx])))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return auc, float(lo), float(hi)


def hosmer_lemeshow_test(y_true, y_prob, max_groups=10):
    """Hosmer-Lemeshow goodness-of-fit test using up to 10 quantile-based groups
    with duplicate quantile boundaries removed."""
    df = pd.DataFrame({"y": np.asarray(y_true, dtype=float), "p": np.asarray(y_prob, dtype=float)})
    df["bin"] = pd.qcut(df["p"], q=max_groups, duplicates="drop")
    grouped = df.groupby("bin", observed=True)
    obs = grouped["y"].sum()
    exp = grouped["p"].sum()
    n_bin = grouped["y"].count()
    denom = exp * (1.0 - exp / n_bin)
    valid = denom > 0
    stat = float(((obs[valid] - exp[valid]) ** 2 / denom[valid]).sum())
    dof = max(int(valid.sum()) - 2, 1)
    pval = float(1.0 - chi2.cdf(stat, dof))
    return stat, pval, int(valid.sum())


def continuous_nri_idi(y_true, p_old, p_new):
    y = np.asarray(y_true, dtype=int)
    p_old = np.asarray(p_old, dtype=float)
    p_new = np.asarray(p_new, dtype=float)
    ev = y == 1
    nev = y == 0
    nri_ev = np.mean(p_new[ev] > p_old[ev]) - np.mean(p_new[ev] < p_old[ev])
    nri_nev = np.mean(p_new[nev] < p_old[nev]) - np.mean(p_new[nev] > p_old[nev])
    nri = float(nri_ev + nri_nev)
    idi = float((np.mean(p_new[ev]) - np.mean(p_old[ev])) - (np.mean(p_new[nev]) - np.mean(p_old[nev])))
    return nri, idi


def threshold_metrics(y_true, y_prob, cutoff=0.50):
    y_true = np.asarray(y_true, dtype=int)
    y_pred = (np.asarray(y_prob, dtype=float) >= cutoff).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    total = tp + tn + fp + fn
    return {
        "AP": float(average_precision_score(y_true, y_prob)),
        "ACC": float((tp + tn) / total) if total else float("nan"),
        "SEN": float(tp / (tp + fn)) if (tp + fn) else float("nan"),
        "SPE": float(tn / (tn + fp)) if (tn + fp) else float("nan"),
        "PPV": float(tp / (tp + fp)) if (tp + fp) else float("nan"),
        "NPV": float(tn / (tn + fn)) if (tn + fn) else float("nan"),
    }


def main():
    parser = argparse.ArgumentParser(description="Fit and evaluate clinical and combined LVSI models.")
    parser.add_argument("--input-csv", type=Path, required=True, help="Patient-level CSV file.")
    parser.add_argument("--train-cohort", type=str, default="TC", help="Training cohort name (default: TC).")
    parser.add_argument("--cutoff", type=float, default=0.50, help="Classification cutoff (default: 0.50).")
    parser.add_argument("--n-boot", type=int, default=1000, help="Bootstrap resamples for primary AUC CIs.")
    parser.add_argument("--seed", type=int, default=2026, help="Random seed for bootstrap CIs.")
    args = parser.parse_args()

    df = pd.read_csv(args.input_csv)
    required_cols = {"cohort", "lvsi", "cervi_lvsi_prob", "figo_stage_group", "scc_preop_binary"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    train_df = df[df["cohort"] == args.train_cohort].copy()
    if train_df.empty:
        raise ValueError(f"No rows found for train cohort '{args.train_cohort}'.")

    clin_cols = ["figo_stage_group", "scc_preop_binary"]
    comb_cols = ["cervi_lvsi_prob", "figo_stage_group", "scc_preop_binary"]

    clinical_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(C=1.0, penalty="l2", solver="lbfgs", max_iter=1000)),
    ])
    combined_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(C=1.0, penalty="l2", solver="lbfgs", max_iter=1000)),
    ])

    clinical_pipe.fit(train_df[clin_cols], train_df["lvsi"])
    combined_pipe.fit(train_df[comb_cols], train_df["lvsi"])

    df["clinical_prob"] = clinical_pipe.predict_proba(df[clin_cols])[:, 1]
    df["combined_prob"] = combined_pipe.predict_proba(df[comb_cols])[:, 1]

    lr_comb = combined_pipe.named_steps["model"]
    print("Combined model standardized coefficients (fitted on training cohort):")
    print(f"  Intercept: {lr_comb.intercept_[0]:.4f}")
    for name, coef in zip(comb_cols, lr_comb.coef_[0]):
        print(f"  {name:18s}: beta={coef:.4f}, OR_per_SD={np.exp(coef):.2f}")

    print("\nCohort-level diagnostic performance:")
    for cohort, sub in df.groupby("cohort", sort=False):
        y = sub["lvsi"].to_numpy()
        for mname, col in [("Clinical", "clinical_prob"), ("Cervi-LVSI", "cervi_lvsi_prob"), ("Combined", "combined_prob")]:
            p = sub[col].to_numpy()
            auc, lo, hi = auc_ci_bootstrap(y, p, n_boot=args.n_boot, seed=args.seed)
            tm = threshold_metrics(y, p, cutoff=args.cutoff)
            hl_stat, hl_p, n_bins = hosmer_lemeshow_test(y, p, max_groups=10)
            print(
                f"  {cohort:5s} | {mname:10s} | AUC={auc:.3f} ({lo:.3f}-{hi:.3f}) | "
                f"AP={tm['AP']:.3f} ACC={tm['ACC']:.3f} SEN={tm['SEN']:.3f} SPE={tm['SPE']:.3f} | "
                f"HL={hl_stat:.3f} (P={hl_p:.3f}, bins={n_bins})"
            )
        nri, idi = continuous_nri_idi(y, sub["clinical_prob"], sub["combined_prob"])
        print(f"  {cohort:5s} | Combined vs Clinical: continuous NRI={nri:.3f}, IDI={idi:.3f}")


if __name__ == "__main__":
    main()
