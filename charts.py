"""Part C Task 5: Three Matplotlib chart functions returning Figures (Agg backend, never saved)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

METROS = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def chart_city_bar(tickets):
    """Return bar chart Figure of mean closed resolution hours across the 4 metro cities."""
    closed = tickets[tickets["resolution_hours"].notna() & tickets["city"].isin(METROS)].copy()
    closed["resolution_hours"] = closed["resolution_hours"].astype(float)
    means = closed.groupby("city")["resolution_hours"].mean().reindex(METROS).fillna(0.0)

    fig, ax = plt.subplots(figsize=(7, 4))
    colors = ["#2563EB", "#64748B", "#DC2626", "#64748B"]
    ax.bar(means.index, means.values, color=colors)
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Mean Resolution Hours")
    ax.set_xlabel("Metro City")
    top_city = means.idxmax()
    ax.set_title(f"Mean Resolution Hours by Metro City ({top_city} Highest at {means[top_city]:.1f}h)")
    fig.tight_layout()
    return fig


def chart_resolution_hist(tickets):
    """Return histogram Figure of closed ticket resolution hours."""
    vals = tickets["resolution_hours"].dropna().astype(float)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(vals, bins=25, color="#E11D48", edgecolor="white", alpha=0.88)
    ax.axvline(vals.median(), color="#111827", linestyle="--", linewidth=1.4)
    ax.set_xlabel("Resolution Hours")
    ax.set_ylabel("Ticket Count")
    ax.set_title(f"Closed Ticket Resolution Hours Distribution (n={len(vals)}, median={vals.median():.1f}h)")
    fig.tight_layout()
    return fig


def chart_corr_heatmap(features):
    """Return correlation matrix heatmap Figure for numeric columns of subscriber_features."""
    num_df = features.select_dtypes(include="number")
    corr = num_df.corr()

    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax, annot_kws={"size": 7})
    ax.set_title(f"Subscriber Feature Correlation Matrix ({corr.shape[0]} Numeric Features)")
    fig.tight_layout()
    return fig
