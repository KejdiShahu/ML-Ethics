from __future__ import annotations

import warnings
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich import box

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────────────────────────────────────
# PARAMETERS / CONSTANTS
# ──────────────────────────────────────────────────────────────────────────────
DATA_DIR = Path("data")
RESULTS_DIR = Path("results")
RANDOM_STATE = 42
TEST_SIZE = 0.25
MAX_ITER = 1000
TREE_MAX_DEPTH = 6
TARGET_COL = "income"
PROTECTED_ATTRS = ["sex", "race"]
AGE_BINS = [0, 25, 35, 45, 55, 65, 100]
AGE_LABELS = ["<25", "25-34", "35-44", "45-54", "55-64", "65+"]
UNDERREP_THRESH = 0.10  # groups below this share of total are flagged
REWEIGHT_ALPHA = 2.0  # multiplier applied to minority-group samples
PRIMARY_MODEL = "logistic_regression"  # "logistic_regression" | "decision_tree"
FIGURE_DPI = 150
PALETTE = "Set2"

console = Console()


# ──────────────────────────────────────────────────────────────────────────────
# HELPERS
# ──────────────────────────────────────────────────────────────────────────────
def ensure_dirs() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)


COLUMNS = [
    "age",
    "workclass",
    "fnlwgt",
    "education",
    "education-num",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "capital-gain",
    "capital-loss",
    "hours-per-week",
    "native-country",
    "income",
]


def load_data() -> pd.DataFrame:
    """Load the four UCI Adult data files from the data/ directory."""
    train_path = DATA_DIR / "adult_train.csv"
    test_path = DATA_DIR / "adult_test.csv"
    main_path = DATA_DIR / "adult.data"

    frames: list[pd.DataFrame] = []
    for p in (train_path, test_path, main_path):
        if p.exists():
            chunk = pd.read_csv(
                p,
                header=0 if p.suffix == ".csv" else None,
                names=None if p.suffix == ".csv" else COLUMNS,
            )
            frames.append(chunk)
            console.print(f"  Loaded [bold]{len(chunk):,}[/bold] rows from {p.name}")
            break  # use the first available source

    if not frames:
        raise FileNotFoundError(
            f"No Adult data file found in {DATA_DIR}. "
            "Place adult.data, adult_train.csv, or adult_test.csv there."
        )

    df = pd.concat(frames, ignore_index=True)

    # Ensure column names are present
    if list(df.columns) != COLUMNS and len(df.columns) == len(COLUMNS):
        df.columns = COLUMNS

    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip().lower().replace("-", "_") for c in df.columns]
    df = df.apply(lambda col: col.map(lambda x: x.strip() if isinstance(x, str) else x))
    df.replace("?", np.nan, inplace=True)
    before = len(df)
    df.dropna(inplace=True)
    console.print(
        f"  Dropped [bold]{before - len(df):,}[/bold] rows with missing values "
        f"([bold]{len(df):,}[/bold] remain)"
    )

    df[TARGET_COL] = df[TARGET_COL].str.replace(".", "", regex=False).str.strip()
    df["label"] = (df[TARGET_COL].str.contains(">50K")).astype(int)
    df["age_group"] = pd.cut(df["age"], bins=AGE_BINS, labels=AGE_LABELS, right=False)
    return df


def encode_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    cat_cols = df.select_dtypes(include="object").columns.tolist()
    cat_cols = [c for c in cat_cols if c not in (TARGET_COL,)]
    df = df.copy()
    for col in cat_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
    drop_cols = [TARGET_COL, "label", "age_group"] + PROTECTED_ATTRS
    feature_cols = [c for c in df.columns if c not in drop_cols]
    return df, feature_cols


def build_model(name: str):
    if name == "logistic_regression":
        return LogisticRegression(max_iter=MAX_ITER, random_state=RANDOM_STATE)
    return DecisionTreeClassifier(max_depth=TREE_MAX_DEPTH, random_state=RANDOM_STATE)


def group_metrics(
    df_split: pd.DataFrame, y_true: np.ndarray, y_pred: np.ndarray, attr: str
) -> pd.DataFrame:
    rows = []
    for grp, idx in df_split.groupby(attr).groups.items():
        mask = df_split.index.isin(idx)
        yt, yp = y_true[mask], y_pred[mask]
        rows.append(
            {
                "group": grp,
                "n": len(yt),
                "accuracy": accuracy_score(yt, yp),
                "precision": precision_score(yt, yp, zero_division=0),
                "recall": recall_score(yt, yp, zero_division=0),
                "f1": f1_score(yt, yp, zero_division=0),
                "positive_rate": yp.mean(),
            }
        )
    return pd.DataFrame(rows).sort_values("group").reset_index(drop=True)


def compute_sample_weights(df_train: pd.DataFrame) -> np.ndarray:
    weights = np.ones(len(df_train))
    for attr in PROTECTED_ATTRS:
        counts = df_train[attr].value_counts(normalize=True)
        minority = counts[counts < UNDERREP_THRESH].index.tolist()
        for grp in minority:
            mask = (df_train[attr] == grp).values
            weights[mask] *= REWEIGHT_ALPHA
    return weights


# ──────────────────────────────────────────────────────────────────────────────
# PRINTING HELPERS
# ──────────────────────────────────────────────────────────────────────────────
def rich_table(title: str, df: pd.DataFrame, float_fmt: str = ".3f") -> None:
    tbl = Table(title=title, box=box.ROUNDED, header_style="bold cyan", show_lines=True)
    for col in df.columns:
        tbl.add_column(str(col), justify="right" if df[col].dtype != object else "left")
    for _, row in df.iterrows():
        cells = []
        for val in row:
            if isinstance(val, float):
                cells.append(f"{val:{float_fmt}}")
            else:
                cells.append(str(val))
        tbl.add_row(*cells)
    console.print(tbl)


def print_overall(label: str, y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    acc = accuracy_score(y_true, y_pred)
    pre = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    console.print(
        f"  Accuracy [bold]{acc:.4f}[/bold]  "
        f"Precision [bold]{pre:.4f}[/bold]  "
        f"Recall [bold]{rec:.4f}[/bold]  "
        f"F1 [bold]{f1:.4f}[/bold]  [{label}]"
    )
    return dict(accuracy=acc, precision=pre, recall=rec, f1=f1)


# ──────────────────────────────────────────────────────────────────────────────
# PLOT HELPERS
# ──────────────────────────────────────────────────────────────────────────────
def save_fig(name: str) -> None:
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / name, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close()


def plot_distribution(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle(
        "EDA – Protected Attribute Distributions", fontsize=13, fontweight="bold"
    )

    for ax, attr in zip(axes[:2], ["sex", "race"]):
        counts = df[attr].value_counts()
        bars = ax.bar(
            counts.index, counts.values, color=sns.color_palette(PALETTE, len(counts))
        )
        ax.set_title(f"Count by {attr.title()}")
        ax.set_ylabel("Count")
        ax.tick_params(axis="x", rotation=30)
        total = counts.sum()
        for bar, cnt in zip(bars, counts.values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 100,
                f"{cnt / total:.1%}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    age_counts = df["age_group"].value_counts().sort_index()
    bars = axes[2].bar(
        age_counts.index.astype(str),
        age_counts.values,
        color=sns.color_palette(PALETTE, len(age_counts)),
    )
    axes[2].set_title("Count by Age Group")
    axes[2].set_ylabel("Count")
    save_fig("eda_distributions.png")


def plot_income_by_attr(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle(
        "EDA – Income >50K Rate by Protected Attribute", fontsize=13, fontweight="bold"
    )
    for ax, attr in zip(axes, ["sex", "race", "age_group"]):
        grp = df.groupby(attr)["label"].mean().sort_values(ascending=False)
        bars = ax.bar(
            grp.index.astype(str),
            grp.values,
            color=sns.color_palette(PALETTE, len(grp)),
        )
        ax.set_title(f">50K Rate by {attr.replace('_', ' ').title()}")
        ax.set_ylabel("Rate")
        ax.tick_params(axis="x", rotation=35)
        ax.set_ylim(0, 0.8)
        for bar, val in zip(bars, grp.values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + 0.01,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    save_fig("eda_income_rates.png")


def plot_fairness_comparison(
    before: pd.DataFrame, after: pd.DataFrame, attr: str, metric: str = "recall"
) -> None:
    merged = (
        before[["group", metric]]
        .rename(columns={metric: "baseline"})
        .merge(
            after[["group", metric]].rename(columns={metric: "reweighted"}), on="group"
        )
    )
    x = np.arange(len(merged))
    width = 0.35
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - width / 2, merged["baseline"], width, label="Baseline", color="#4C9BE8")
    ax.bar(
        x + width / 2, merged["reweighted"], width, label="Reweighted", color="#E8834C"
    )
    ax.set_xticks(x)
    ax.set_xticklabels(merged["group"], rotation=30, ha="right")
    ax.set_title(f"Fairness Comparison – {metric.title()} by {attr.title()}")
    ax.set_ylabel(metric.title())
    ax.legend()
    ax.set_ylim(0, 1.0)
    save_fig(f"fairness_{attr}_{metric}.png")


def plot_confusion_matrices(y_true_b, y_pred_b, y_true_r, y_pred_r) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, yt, yp, title in zip(
        axes,
        [y_true_b, y_true_r],
        [y_pred_b, y_pred_r],
        ["Baseline", "Reweighted"],
    ):
        cm = confusion_matrix(yt, yp)
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            ax=ax,
            xticklabels=["<=50K", ">50K"],
            yticklabels=["<=50K", ">50K"],
        )
        ax.set_title(f"Confusion Matrix – {title}")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    save_fig("confusion_matrices.png")


# ──────────────────────────────────────────────────────────────────────────────
# MAIN PIPELINE
# ──────────────────────────────────────────────────────────────────────────────
def main() -> None:
    ensure_dirs()

    console.rule("[bold blue]UCI Adult – Fairness-Aware ML Pipeline[/bold blue]")

    # ── 1. LOAD & CLEAN ───────────────────────────────────────────────────────
    console.print(Panel("[bold]Step 1 · Load & Clean Data[/bold]", expand=False))
    raw = load_data()
    console.print(f"  Raw shape: {raw.shape}")
    df = clean_data(raw)
    df.to_csv(DATA_DIR / "adult_clean.csv", index=False)
    console.print(f"  Clean shape: [bold]{df.shape}[/bold]")

    # ── 2. EDA ────────────────────────────────────────────────────────────────
    console.print(
        Panel("[bold]Step 2 · Exploratory Data Analysis[/bold]", expand=False)
    )

    for attr in PROTECTED_ATTRS:
        counts = df[attr].value_counts()
        shares = counts / len(df)
        tbl = pd.DataFrame({"count": counts, "share": shares}).reset_index()
        tbl.columns = [attr, "count", "share"]
        rich_table(f"Distribution by {attr.title()}", tbl, float_fmt=".3f")

    age_tbl = df["age_group"].value_counts().sort_index().reset_index()
    age_tbl.columns = ["age_group", "count"]
    age_tbl["share"] = age_tbl["count"] / len(df)
    rich_table("Distribution by Age Group", age_tbl)

    console.print(
        "\n[bold yellow]⚠  Underrepresented groups (share < "
        f"{UNDERREP_THRESH:.0%}):[/bold yellow]"
    )
    underrep = []
    for attr in PROTECTED_ATTRS:
        for grp, share in (df[attr].value_counts(normalize=True)).items():
            if share < UNDERREP_THRESH:
                underrep.append((attr, grp, share))
                console.print(f"  [red]•[/red] {attr}={grp}  ({share:.2%})")

    overall_label = df["label"].value_counts(normalize=True)
    console.print(
        f"\n  Class balance  <=50K: {overall_label.get(0, 0):.2%}  "
        f">50K: {overall_label.get(1, 0):.2%}"
    )

    plot_distribution(df)
    plot_income_by_attr(df)
    console.print("  Saved EDA plots → results/")

    # ── 3. FEATURE ENGINEERING ────────────────────────────────────────────────
    console.print(Panel("[bold]Step 3 · Feature Engineering[/bold]", expand=False))
    df_enc, feature_cols = encode_features(df)
    console.print(f"  Features used: [bold]{len(feature_cols)}[/bold] → {feature_cols}")

    X = df_enc[feature_cols].values
    y = df_enc["label"].values

    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X, y, df_enc.index, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    df_test = df.loc[idx_test].reset_index(drop=True)
    df_train = df.loc[idx_train].reset_index(drop=True)
    console.print(
        f"  Train: [bold]{len(X_train):,}[/bold]  Test: [bold]{len(X_test):,}[/bold]"
    )

    # ── 4. BASELINE MODEL ─────────────────────────────────────────────────────
    console.print(
        Panel(f"[bold]Step 4 · Baseline Model ({PRIMARY_MODEL})[/bold]", expand=False)
    )
    baseline_model = build_model(PRIMARY_MODEL)

    with Progress(
        SpinnerColumn(),
        TextColumn("{task.description}"),
        console=console,
        transient=True,
    ) as prog:
        prog.add_task("Training baseline…", total=None)
        baseline_model.fit(X_train, y_train)

    y_pred_base = baseline_model.predict(X_test)
    base_overall = print_overall("baseline", y_test, y_pred_base)

    console.print("\n[bold]Per-group metrics – Baseline[/bold]")
    base_metrics: dict[str, pd.DataFrame] = {}
    for attr in PROTECTED_ATTRS:
        gm = group_metrics(df_test, y_test, y_pred_base, attr)
        base_metrics[attr] = gm
        rich_table(f"Baseline · {attr.title()}", gm)

    # ── 5. FAIRNESS ANALYSIS ──────────────────────────────────────────────────
    console.print(
        Panel("[bold]Step 5 · Fairness Analysis (Baseline)[/bold]", expand=False)
    )
    for attr in PROTECTED_ATTRS:
        gm = base_metrics[attr]
        recall_gap = gm["recall"].max() - gm["recall"].min()
        pr_gap = gm["positive_rate"].max() - gm["positive_rate"].min()
        console.print(
            f"  [bold]{attr.title()}[/bold]  "
            f"Recall gap: [yellow]{recall_gap:.3f}[/yellow]  "
            f"Positive-rate gap: [yellow]{pr_gap:.3f}[/yellow]"
        )

    # ── 6. REWEIGHTING MITIGATION ─────────────────────────────────────────────
    console.print(
        Panel("[bold]Step 6 · Mitigation – Sample Reweighting[/bold]", expand=False)
    )
    sample_weights = compute_sample_weights(df_train)
    unique, cnts = np.unique(sample_weights, return_counts=True)
    for w, c in zip(unique, cnts):
        console.print(f"  weight={w:.1f} → [bold]{c:,}[/bold] samples")

    fair_model = build_model(PRIMARY_MODEL)
    with Progress(
        SpinnerColumn(),
        TextColumn("{task.description}"),
        console=console,
        transient=True,
    ) as prog:
        prog.add_task("Training reweighted model…", total=None)
        fair_model.fit(X_train, y_train, sample_weight=sample_weights)

    y_pred_fair = fair_model.predict(X_test)
    fair_overall = print_overall("reweighted", y_test, y_pred_fair)

    console.print("\n[bold]Per-group metrics – Reweighted[/bold]")
    fair_metrics: dict[str, pd.DataFrame] = {}
    for attr in PROTECTED_ATTRS:
        gm = group_metrics(df_test, y_test, y_pred_fair, attr)
        fair_metrics[attr] = gm
        rich_table(f"Reweighted · {attr.title()}", gm)

    # ── 7. COMPARISON PLOTS ───────────────────────────────────────────────────
    console.print(Panel("[bold]Step 7 · Plots & Artefacts[/bold]", expand=False))
    for attr in PROTECTED_ATTRS:
        plot_fairness_comparison(base_metrics[attr], fair_metrics[attr], attr, "recall")
        plot_fairness_comparison(
            base_metrics[attr], fair_metrics[attr], attr, "positive_rate"
        )
    plot_confusion_matrices(y_test, y_pred_base, y_test, y_pred_fair)
    console.print("  Saved fairness & confusion-matrix plots → results/")

    # ── 8. SAVE METRICS ───────────────────────────────────────────────────────
    summary = {
        "baseline_overall": base_overall,
        "reweighted_overall": fair_overall,
        "underrepresented_groups": [
            {"attr": a, "group": str(g), "share": round(s, 4)} for a, g, s in underrep
        ],
        "fairness_gaps": {},
    }
    for attr in PROTECTED_ATTRS:
        bm = base_metrics[attr].set_index("group")
        fm = fair_metrics[attr].set_index("group")
        summary["fairness_gaps"][attr] = {
            "baseline_recall_gap": round(bm["recall"].max() - bm["recall"].min(), 4),
            "reweighted_recall_gap": round(fm["recall"].max() - fm["recall"].min(), 4),
            "baseline_pr_gap": round(
                bm["positive_rate"].max() - bm["positive_rate"].min(), 4
            ),
            "reweighted_pr_gap": round(
                fm["positive_rate"].max() - fm["positive_rate"].min(), 4
            ),
        }
        base_metrics[attr].to_csv(
            RESULTS_DIR / f"metrics_baseline_{attr}.csv", index=False
        )
        fair_metrics[attr].to_csv(
            RESULTS_DIR / f"metrics_reweighted_{attr}.csv", index=False
        )

    with open(RESULTS_DIR / "summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)

    # ── 9. DISCUSSION ─────────────────────────────────────────────────────────
    console.rule("[bold green]Discussion[/bold green]")
    discussion = """
[bold]Accuracy vs Fairness – the core tension[/bold]

The baseline model maximises predictive accuracy on the full dataset, but the
Adult census data encodes historical inequalities: women and racial minorities
are systematically underrepresented in the >50K class. A model trained without
correction learns and replicates those inequalities, yielding higher recall for
the majority group (White men) and lower recall for minorities.

[bold]What reweighting does[/bold]

By amplying the loss contribution of underrepresented-group samples, the model
is nudged to improve its minority-group recall. The tradeoff is a modest drop
in overall accuracy – the model sacrifices some performance on the majority
group to close the recall/positive-rate gap.

[bold]Should we prioritise accuracy or fairness?[/bold]

It depends on deployment context:
  • High-stakes decisions (hiring, lending, parole) – fairness must come first.
    Disparate recall means the model systematically disadvantages minorities,
    which is both ethically wrong and legally problematic (disparate-impact law).
  • Low-stakes analytics – a small fairness gap may be acceptable if it enables
    significantly better predictions.

Reweighting is a simple, interpretable first step. More advanced techniques
(adversarial debiasing, post-processing threshold adjustment, fairness
constraints during training) can further close gaps with smaller accuracy costs.
The right choice is to measure both dimensions, be transparent about trade-offs,
and involve domain experts and affected communities in the decision.
    """.strip()
    console.print(Panel(discussion, title="Accuracy vs Fairness", expand=True))

    console.rule(
        "[bold blue]Pipeline complete – results saved to [italic]results/[/italic][/bold blue]"
    )


if __name__ == "__main__":
    main()
