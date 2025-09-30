#!/usr/bin/env python3
import argparse
from pathlib import Path
import glob
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

REQUIRED_COLS = {
    "subject","relation","object","label","language",
    "shots","cot","qa_label_correct","cg_label_correct"
}

# ---------- IO & cleaning ----------
def read_csv_safe(path):
    return pd.read_csv(path, encoding="utf-8-sig")

def coerce_bool(col):
    # Handles bool, 'True'/'False', 1/0
    return col.astype(str).str.lower().isin(["true","1","yes"])

def ensure_schema(df):
    missing = REQUIRED_COLS - set(df.columns)
    if missing:
        raise SystemExit(f"Missing columns: {missing}. "
                         f"Expected at least: {sorted(REQUIRED_COLS)}")
    # Normalize dtypes
    df["label"] = df["label"].astype(str).str.lower()
    df["language"] = df["language"].astype(str).str.lower()
    df["cot"] = df["cot"].astype(str).str.lower()
    # shots sometimes comes as string
    try:
        df["shots"] = df["shots"].astype(int)
    except Exception:
        df["shots"] = pd.to_numeric(df["shots"], errors="coerce").fillna(0).astype(int)
    # Normalize booleans
    if df["qa_label_correct"].dtype != bool:
        df["qa_label_correct"] = coerce_bool(df["qa_label_correct"])
    if df["cg_label_correct"].dtype != bool:
        df["cg_label_correct"] = coerce_bool(df["cg_label_correct"])
    return df

def load_results(args):
    parts = []
    if args.raw:
        for p in glob.glob(args.raw):
            parts.append(read_csv_safe(p))
    else:
        if args.ua_raw:
            for p in glob.glob(args.ua_raw):
                parts.append(read_csv_safe(p))
        if args.en_raw:
            for p in glob.glob(args.en_raw):
                parts.append(read_csv_safe(p))
    if not parts:
        raise SystemExit("Provide --raw (can be a glob) OR (--ua_raw and/or --en_raw).")
    df = pd.concat(parts, ignore_index=True)
    return ensure_schema(df)

# ---------- Metrics ----------
def summarize(df):
    n = len(df)
    qa_tp = ((df.label=="positive") & (df.qa_label_correct)).sum()
    qa_tn = ((df.label=="negative") & (df.qa_label_correct)).sum()
    cg_tp = ((df.label=="positive") & (df.cg_label_correct)).sum()
    cg_tn = ((df.label=="negative") & (df.cg_label_correct)).sum()
    qa_acc = (qa_tp+qa_tn)/max(1,n)
    cg_acc = (cg_tp+cg_tn)/max(1,n)
    cns    = (df.qa_label_correct == df.cg_label_correct).mean()
    bcr    = (df.qa_label_correct & ~df.cg_label_correct).mean()
    neg = df[df.label=="negative"]
    bcr_neg = ((neg.qa_label_correct) & (~neg.cg_label_correct)).mean() if len(neg) else np.nan
    cg_tn_rate_neg = (neg.cg_label_correct.mean() if len(neg) else np.nan)
    return pd.Series(dict(
        n=n,
        QA_TP=qa_tp, QA_TN=qa_tn, QA_Acc=round(qa_acc*100,2),
        CG_TP=cg_tp, CG_TN=cg_tn, CG_Acc=round(cg_acc*100,2),
        Consistency=round(cns*100,2),
        BeliefConflictRate=round(bcr*100,2),
        BeliefConflictRate_Neg=round((bcr_neg*100) if pd.notna(bcr_neg) else np.nan, 2),
        CG_TN_rate_neg=round((cg_tn_rate_neg*100) if pd.notna(cg_tn_rate_neg) else np.nan, 2),
    ))

# ---------- Table ----------
def save_main_table(raw, out_tex):
    table = (raw.groupby(["language","shots","cot"], as_index=False)
                 .apply(lambda g: summarize(g.reset_index(drop=True)))
                 .reset_index(drop=True))
    Path(out_tex).parent.mkdir(parents=True, exist_ok=True)
    with open(out_tex, "w", encoding="utf-8") as f:
        f.write(table.to_latex(index=False, escape=True))
    print(f"[OK] wrote {out_tex}")
    return table

# ---------- Plots ----------
def _save(fig_path_base):
    fig_path_base = Path(fig_path_base)
    fig_path_base.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(fig_path_base.with_suffix(".pdf"), bbox_inches="tight")
    plt.savefig(fig_path_base.with_suffix(".png"), dpi=200, bbox_inches="tight")
    plt.close()
    print(f"[OK] wrote {fig_path_base.with_suffix('.pdf')} and .png")

def plot_bcr(raw, outdir):
    # Overall BCR
    bcr = (raw.assign(q_ok=raw.qa_label_correct, cg_ok=raw.cg_label_correct)
               .groupby(["language","shots","cot"])
               .apply(lambda g: (g.q_ok & ~g.cg_ok).mean())
               .reset_index(name="BCR"))
    # BCR on negatives only
    neg = raw[raw.label=="negative"].copy()
    bcr_neg = (neg.assign(q_ok=neg.qa_label_correct, cg_ok=neg.cg_label_correct)
                   .groupby(["language","shots","cot"])
                   .apply(lambda g: (g.q_ok & ~g.cg_ok).mean())
                   .reset_index(name="BCR_neg"))

    # Merge for convenience (language × shots × cot)
    merged = pd.merge(bcr, bcr_neg, on=["language","shots","cot"], how="outer")

    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    for (shots,cot), sub in merged.groupby(["shots","cot"]):
        sub = sub.sort_values("language")
        xs = np.arange(len(sub))
        width = 0.4
        plt.figure(figsize=(6.4,4.2))
        plt.bar(xs - width/2, sub["BCR"]*100, width=width, label="BCR (overall)")
        plt.bar(xs + width/2, sub["BCR_neg"]*100, width=width, label="BCR (negatives)")
        plt.xticks(xs, sub["language"])
        plt.ylabel("Belief Conflict Rate (%)")
        plt.title(f"BCR by language (shots={shots}, CoT={cot})")
        plt.legend(frameon=False)
        plt.tight_layout()
        _save(outdir / f"fig_bcr_s{shots}_cot_{cot}")

def plot_kshot_cg_tn_neg(raw, outdir):
    neg = raw[raw.label=="negative"].copy()
    cg_tn = (neg.groupby(["language","shots","cot"])
                 .apply(lambda g: g.cg_label_correct.mean())
                 .reset_index(name="CG_TN_rate"))
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    for (lang,cot), sub in cg_tn.groupby(["language","cot"]):
        sub = sub.sort_values("shots")
        plt.figure(figsize=(6.4,4.2))
        plt.plot(sub["shots"], sub["CG_TN_rate"]*100, marker="o")
        plt.xlabel("shots")
        plt.ylabel("CG True Negative on negatives (%)")
        plt.title(f"k-shot curve — {lang}, CoT={cot}")
        plt.grid(True, linestyle="--", linewidth=0.5)
        plt.tight_layout()
        _save(outdir / f"fig_kshot_cg_tn_neg_{lang}_cot_{cot}")

def plot_per_relation_tn(raw, outdir):
    neg = raw[raw.label=="negative"].copy()
    if neg.empty:
        print("[WARN] No negative items found; skipping per-relation TN plot.")
        return
    per_rel = (neg.groupby(["language","relation"])
                   .apply(lambda g: g.cg_label_correct.mean())
                   .reset_index(name="TN_rate"))
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    for lang, sub in per_rel.groupby("language"):
        sub = sub.sort_values("TN_rate", ascending=False)
        xs = np.arange(len(sub))
        plt.figure(figsize=(7.2,5.0))
        plt.bar(xs, sub["TN_rate"]*100)
        plt.xticks(xs, sub["relation"], rotation=30, ha="right")
        plt.ylabel("CG True Negative on negatives (%)")
        plt.title(f"Per-relation CG TN — {lang}")
        plt.tight_layout()
        _save(outdir / f"fig_per_relation_tn_{lang}")

def plot_acc_overview(raw, outdir):
    # Optional: QA/CG accuracy by language × shots × cot
    acc = (raw.groupby(["language","shots","cot"])
               .apply(lambda g: pd.Series({
                   "QA_Acc": (g.qa_label_correct.mean()*100),
                   "CG_Acc": (g.cg_label_correct.mean()*100)
               }))
               .reset_index())
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    for (shots,cot), sub in acc.groupby(["shots","cot"]):
        sub = sub.sort_values("language")
        xs = np.arange(len(sub))
        w = 0.4
        plt.figure(figsize=(6.4,4.2))
        plt.bar(xs - w/2, sub["QA_Acc"], width=w, label="QA Acc")
        plt.bar(xs + w/2, sub["CG_Acc"], width=w, label="CG Acc")
        plt.xticks(xs, sub["language"])
        plt.ylabel("Accuracy (%)")
        plt.title(f"QA vs CG accuracy (shots={shots}, CoT={cot})")
        plt.legend(frameon=False)
        plt.tight_layout()
        _save(outdir / f"fig_acc_s{shots}_cot_{cot}")

# ---------- Main ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", help="Path or glob to mixed results_raw.csv (both languages)")
    ap.add_argument("--ua_raw", help="Path or glob to UA results_raw.csv")
    ap.add_argument("--en_raw", help="Path or glob to EN results_raw.csv")
    ap.add_argument("--figdir", default="figs")
    ap.add_argument("--tabledir", default="tables")
    args = ap.parse_args()

    raw = load_results(args)
    # Expect columns listed in REQUIRED_COLS; already checked.

    table_path = str(Path(args.tabledir) / "table_main.tex")
    save_main_table(raw, table_path)
    plot_bcr(raw, args.figdir)
    plot_kshot_cg_tn_neg(raw, args.figdir)
    plot_per_relation_tn(raw, args.figdir)
    plot_acc_overview(raw, args.figdir)

    print("[DONE] Figures in", args.figdir, "| Table in", table_path)

if __name__ == "__main__":
    main()

