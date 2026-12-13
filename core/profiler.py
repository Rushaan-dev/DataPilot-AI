from __future__ import annotations

import pandas as pd


def build_profile(df: pd.DataFrame) -> dict:
    """Return a compact, JSON-safe profile. Raw dataset rows are not included."""
    columns = []
    for name in df.columns:
        series = df[name]
        columns.append(
            {
                "name": str(name),
                "dtype": str(series.dtype),
                "missing": int(series.isna().sum()),
                "unique": int(series.nunique(dropna=True)),
            }
        )

    numeric = df.select_dtypes(include="number")
    numeric_summary = {}
    if not numeric.empty:
        desc = numeric.describe().replace({float("inf"): None, float("-inf"): None})
        numeric_summary = {
            str(col): {
                str(index): (None if pd.isna(value) else float(value))
                for index, value in desc[col].items()
            }
            for col in desc.columns
        }

    return {
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "duplicate_rows": int(df.duplicated().sum()),
        "columns": columns,
        "numeric_summary": numeric_summary,
    }


def data_quality_report(df: pd.DataFrame) -> pd.DataFrame:
    report = pd.DataFrame(
        {
            "Column": [str(c) for c in df.columns],
            "Data type": [str(df[c].dtype) for c in df.columns],
            "Missing values": [int(df[c].isna().sum()) for c in df.columns],
            "Missing (%)": [
                round(float(df[c].isna().mean() * 100), 2) for c in df.columns
            ],
            "Unique values": [int(df[c].nunique(dropna=True)) for c in df.columns],
        }
    )
    return report
