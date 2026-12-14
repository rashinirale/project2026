"""Contract and edge-case tests for the three Matplotlib chart functions in charts.py."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from charts import chart_city_bar, chart_corr_heatmap, chart_resolution_hist


def test_city_bar_contract():
    tickets = pd.read_csv("data/clean/tickets.csv")
    fig = chart_city_bar(tickets)
    ax = fig.axes[0]
    assert any(ch.isdigit() for ch in ax.get_title())
    assert ax.get_ylim()[0] == 0
    assert ax.get_legend() is None
    plt.close(fig)


def test_resolution_hist_contract():
    tickets = pd.read_csv("data/clean/tickets.csv")
    fig = chart_resolution_hist(tickets)
    ax = fig.axes[0]
    assert any(ch.isdigit() for ch in ax.get_title())
    assert len(ax.patches) > 5
    plt.close(fig)


def test_corr_heatmap_contract():
    features = pd.read_csv("outputs/subscriber_features.csv")
    fig = chart_corr_heatmap(features)
    ax = fig.axes[0]
    assert any(ch.isdigit() for ch in ax.get_title())
    plt.close(fig)


def test_city_bar_handles_missing_city_closed_tickets():
    tickets = pd.DataFrame([
        {"city": "Bengaluru", "resolution_hours": 10.0},
        {"city": "Delhi", "resolution_hours": np.nan},
        {"city": "Hyderabad", "resolution_hours": 25.0},
    ])
    fig = chart_city_bar(tickets)
    ax = fig.axes[0]
    assert ax.get_ylim()[0] == 0
    assert any(ch.isdigit() for ch in ax.get_title())
    assert len(ax.patches) == 4
    plt.close(fig)


def test_resolution_hist_ignores_open_ticket_nans():
    tickets = pd.DataFrame([
        {"resolution_hours": float(i)} for i in range(1, 20)
    ] + [{"resolution_hours": np.nan}, {"resolution_hours": np.nan}])
    fig = chart_resolution_hist(tickets)
    ax = fig.axes[0]
    assert "n=19" in ax.get_title()
    assert len(ax.patches) > 5
    plt.close(fig)


def test_corr_heatmap_handles_nans():
    features = pd.DataFrame({
        "a": [1.0, 2.0, np.nan, 4.0],
        "b": [2.0, 4.0, 6.0, 8.0],
        "text_col": ["x", "y", "z", "w"],
    })
    fig = chart_corr_heatmap(features)
    ax = fig.axes[0]
    assert "2 Numeric Features" in ax.get_title()
    plt.close(fig)
