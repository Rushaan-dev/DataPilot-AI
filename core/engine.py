from __future__ import annotations

import pandas as pd


def _coerce_for_series(series: pd.Series, value):
    if pd.api.types.is_numeric_dtype(series):
        try:
            return pd.to_numeric(value)
        except (TypeError, ValueError):
            return value
    return value


def apply_filters(df: pd.DataFrame, filters: list[dict]) -> pd.DataFrame:
    result = df.copy()
    for item in filters or []:
        column = item["column"]
        operator = item["operator"]
        value = item.get("value")
        series = result[column]

        if operator == "is_null":
            mask = series.isna()
        elif operator == "not_null":
            mask = series.notna()
        elif operator == "contains":
            mask = series.astype("string").str.contains(
                str(value), case=False, na=False, regex=False
            )
        elif operator == "in":
            values = [_coerce_for_series(series, v) for v in value]
            mask = series.isin(values)
        else:
            compare_value = _coerce_for_series(series, value)
            if operator == "equals":
                mask = series == compare_value
            elif operator == "not_equals":
                mask = series != compare_value
            elif operator == "gt":
                mask = series > compare_value
            elif operator == "gte":
                mask = series >= compare_value
            elif operator == "lt":
                mask = series < compare_value
            elif operator == "lte":
                mask = series <= compare_value
            else:
                raise ValueError(f"Unsupported filter operator: {operator}")
        result = result.loc[mask].copy()
    return result


def execute_plan(df: pd.DataFrame, plan: dict) -> pd.DataFrame:
    """Execute only a validated, allowlisted plan using local pandas operations."""
    intent = plan["intent"]
    work = apply_filters(df, plan.get("filters", []))

    if intent == "preview":
        return work.head(20).copy()

    if intent == "unknown":
        return pd.DataFrame()

    if intent == "missing_values":
        report = pd.DataFrame({
            "Column": [str(c) for c in work.columns],
            "Missing values": [int(work[c].isna().sum()) for c in work.columns],
            "Missing (%)": [
                round(float(work[c].isna().mean() * 100), 2) for c in work.columns
            ],
        })
        return report.sort_values("Missing values", ascending=False).reset_index(drop=True)

    if intent == "duplicates":
        return pd.DataFrame([{
            "Duplicate rows": int(work.duplicated().sum()),
            "Total rows": int(len(work)),
            "Duplicate percentage": round(float(work.duplicated().mean() * 100), 2) if len(work) else 0.0,
        }])

    if intent == "filter":
        cols = plan.get("columns")
        return work[cols].copy() if cols else work.head(1000).copy()

    if intent in {"sort", "top_n"}:
        result = work.sort_values(
            by=plan["sort_by"],
            ascending=plan.get("ascending", False),
            na_position="last",
        )
        result = result.head(plan.get("limit", 20))
        cols = plan.get("columns")
        return result[cols].copy() if cols else result.copy()

    if intent == "value_counts":
        counts = work[plan["column"]].value_counts(dropna=False).head(
            plan.get("limit", 20)
        )
        return counts.rename_axis(plan["column"]).reset_index(name="count")

    if intent == "describe":
        cols = plan.get("columns") or list(work.columns)
        if not cols:
            return pd.DataFrame()
        summary = work[cols].describe(include="all").transpose()
        summary.index.name = "column"
        return summary.reset_index()

    if intent == "correlation":
        cols = plan.get("columns")
        numeric = work[cols] if cols else work.select_dtypes(include="number")
        numeric = numeric.select_dtypes(include="number")
        if numeric.shape[1] < 2:
            raise ValueError("Correlation requires at least two numeric columns.")
        return numeric.corr().rename_axis("column").reset_index()

    if intent == "aggregate":
        group_by = plan.get("group_by", [])
        named_aggs = plan["aggregations"]
        if group_by:
            kwargs = {
                item["alias"]: (item["column"], item["function"])
                for item in named_aggs
            }
            result = work.groupby(group_by, dropna=False).agg(**kwargs).reset_index()
        else:
            values = {}
            for item in named_aggs:
                series = work[item["column"]]
                values[item["alias"]] = getattr(series, item["function"])()
            result = pd.DataFrame([values])
        return result.head(1000)

    if intent == "chart":
        return work.head(plan.get("limit", 1000)).copy()

    raise ValueError(f"Unsupported intent: {intent}")


def result_summary(result: pd.DataFrame) -> str:
    if result.empty:
        return "The analysis completed, but no rows matched the request."
    if result.shape == (1, 1):
        value = result.iat[0, 0]
        return f"Result: {value}"
    return f"Returned {len(result):,} rows and {len(result.columns):,} columns."
