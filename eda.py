"""
Exploratory Data Analysis — Defect Detection in Hot Rolling
Run: python src/eda.py
Generates: reports/eda_report.html
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from scipy import stats
import os

sns.set_theme(style="whitegrid", palette="muted")
os.makedirs("reports", exist_ok=True)

TRAIN_PATH = "data/train.csv"

# ─────────────────────────────────────────────
def load_and_summarise(path):
    df = pd.read_csv(path)
    print("=" * 60)
    print(f"Shape         : {df.shape}")
    print(f"Missing values: {df.isnull().sum().sum()}")
    print(f"\nClass distribution:")
    print(df["Y"].value_counts())
    print(f"  Defect rate : {df['Y'].mean() * 100:.2f}%")
    print("=" * 60)
    return df


def plot_class_distribution(df):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    counts = df["Y"].value_counts()

    axes[0].bar(["No Defect (0)", "Defect (1)"], counts.values,
                color=["#4C9BE8", "#E85D3A"], edgecolor="white", linewidth=1.5)
    axes[0].set_title("Class Distribution", fontweight="bold")
    axes[0].set_ylabel("Count")
    for i, v in enumerate(counts.values):
        axes[0].text(i, v + 5, str(v), ha="center", fontweight="bold")

    axes[1].pie(counts.values, labels=["No Defect", "Defect"],
                colors=["#4C9BE8", "#E85D3A"], autopct="%1.1f%%",
                startangle=90, textprops={"fontsize": 12})
    axes[1].set_title("Class Proportion", fontweight="bold")

    plt.tight_layout()
    plt.savefig("reports/01_class_distribution.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("✅ Saved: reports/01_class_distribution.png")


def plot_feature_distributions(df, n_features=12):
    feature_cols = [c for c in df.columns if c.startswith("X")][:n_features]
    fig, axes = plt.subplots(3, 4, figsize=(16, 10))
    axes = axes.flatten()

    for i, col in enumerate(feature_cols):
        ax = axes[i]
        for label, color in [(0, "#4C9BE8"), (1, "#E85D3A")]:
            subset = df[df["Y"] == label][col].dropna()
            ax.hist(subset, bins=40, alpha=0.6, color=color,
                    label=f"{'Defect' if label else 'No Defect'}", density=True)
        ax.set_title(col, fontsize=9)
        ax.legend(fontsize=7)
        ax.set_xlabel("")

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    plt.suptitle("Feature Distributions by Class (first 12 features)",
                 fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig("reports/02_feature_distributions.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("✅ Saved: reports/02_feature_distributions.png")


def plot_correlation_heatmap(df):
    feature_cols = [c for c in df.columns if c.startswith("X")]
    corr = df[feature_cols + ["Y"]].corr()

    # Find top 20 features correlated with Y
    top_features = corr["Y"].abs().sort_values(ascending=False).index[1:21].tolist()
    corr_sub = df[top_features + ["Y"]].corr()

    fig, ax = plt.subplots(figsize=(14, 12))
    mask = np.triu(np.ones_like(corr_sub, dtype=bool))
    sns.heatmap(corr_sub, mask=mask, cmap="RdBu_r", center=0,
                annot=True, fmt=".2f", linewidths=0.5,
                ax=ax, cbar_kws={"shrink": 0.8})
    ax.set_title("Correlation Matrix — Top 20 Features + Target",
                 fontsize=13, fontweight="bold", pad=15)
    plt.tight_layout()
    plt.savefig("reports/03_correlation_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("✅ Saved: reports/03_correlation_heatmap.png")


def plot_top_discriminative_features(df, n=10):
    feature_cols = [c for c in df.columns if c.startswith("X")]
    # Mann-Whitney U test to rank features
    scores = {}
    for col in feature_cols:
        a = df[df["Y"] == 0][col].dropna()
        b = df[df["Y"] == 1][col].dropna()
        _, p = stats.mannwhitneyu(a, b, alternative="two-sided")
        scores[col] = -np.log10(p + 1e-300)  # -log10(p): higher = more discriminative

    top = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:n]
    names, vals = zip(*top)

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.barh(names[::-1], vals[::-1], color="#4C9BE8", edgecolor="white")
    ax.set_xlabel("-log10(p-value) from Mann-Whitney U", fontsize=10)
    ax.set_title(f"Top {n} Most Discriminative Features", fontsize=12, fontweight="bold")
    ax.axvline(x=-np.log10(0.05), color="red", linestyle="--", label="p=0.05")
    ax.legend()
    plt.tight_layout()
    plt.savefig("reports/04_discriminative_features.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("✅ Saved: reports/04_discriminative_features.png")


def plot_missing_values(df):
    missing = df.isnull().sum()
    if missing.sum() == 0:
        print("ℹ️  No missing values found.")
        return
    missing = missing[missing > 0].sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(10, 4))
    missing.plot(kind="bar", ax=ax, color="#E85D3A")
    ax.set_title("Missing Values per Feature", fontweight="bold")
    ax.set_ylabel("Count")
    plt.tight_layout()
    plt.savefig("reports/05_missing_values.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("✅ Saved: reports/05_missing_values.png")


if __name__ == "__main__":
    df = load_and_summarise(TRAIN_PATH)
    plot_class_distribution(df)
    plot_feature_distributions(df)
    plot_correlation_heatmap(df)
    plot_top_discriminative_features(df)
    plot_missing_values(df)
    print("\n🎉 EDA complete. All charts saved in reports/")