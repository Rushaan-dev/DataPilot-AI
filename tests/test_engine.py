import pandas as pd
import pytest

from core.engine import execute_plan


@pytest.fixture
def sample_df():
    return pd.DataFrame(
        {
            "Region": ["North", "South", "North", "South"],
            "Sales": [100, 200, 300, 400],
            "Profit": [10, 20, 30, 40],
            "Product": ["A", "A", "B", "B"],
        }
    )


def test_grouped_aggregation(sample_df):
    result = execute_plan(
        sample_df,
        {
            "intent": "aggregate",
            "filters": [],
            "group_by": ["Region"],
            "aggregations": [
                {"column": "Sales", "function": "sum", "alias": "total_sales"}
            ],
        },
    )
    values = dict(zip(result["Region"], result["total_sales"]))
    assert values == {"North": 400, "South": 600}


def test_filter_and_sort(sample_df):
    result = execute_plan(
        sample_df,
        {
            "intent": "top_n",
            "filters": [{"column": "Region", "operator": "equals", "value": "North"}],
            "sort_by": "Sales",
            "ascending": False,
            "limit": 1,
        },
    )
    assert len(result) == 1
    assert result.iloc[0]["Sales"] == 300


def test_value_counts(sample_df):
    result = execute_plan(
        sample_df,
        {"intent": "value_counts", "filters": [], "column": "Product", "limit": 5},
    )
    counts = dict(zip(result["Product"], result["count"]))
    assert counts == {"A": 2, "B": 2}


def test_correlation(sample_df):
    result = execute_plan(
        sample_df,
        {"intent": "correlation", "filters": [], "columns": ["Sales", "Profit"]},
    )
    assert "Sales" in result.columns
    assert "Profit" in result.columns


def test_preview(sample_df):
    result = execute_plan(sample_df, {"intent": "preview", "filters": []})
    assert len(result) == 4



def test_missing_values_report():
    df = pd.DataFrame({"A": [1, None, 3], "B": ["x", "y", "z"]})
    result = execute_plan(df, {"intent": "missing_values", "filters": []})
    row = result[result["Column"] == "A"].iloc[0]
    assert row["Missing values"] == 1
    assert row["Missing (%)"] == 33.33


def test_duplicate_report():
    df = pd.DataFrame({"A": [1, 1, 2], "B": ["x", "x", "y"]})
    result = execute_plan(df, {"intent": "duplicates", "filters": []})
    assert result.iloc[0]["Duplicate rows"] == 1
