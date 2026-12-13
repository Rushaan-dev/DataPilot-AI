from __future__ import annotations

import json


def pandas_code_preview(plan: dict) -> str:
    """
    Create a readable equivalent Pandas snippet for transparency.
    This text is display-only and is never executed.
    """
    lines = ["# Equivalent Pandas operations (display only)", "result = df.copy()"]

    for item in plan.get("filters", []):
        col = repr(item["column"])
        op = item["operator"]
        val = repr(item.get("value"))
        if op == "equals":
            lines.append(f"result = result[result[{col}] == {val}]")
        elif op == "not_equals":
            lines.append(f"result = result[result[{col}] != {val}]")
        elif op == "contains":
            lines.append(
                f"result = result[result[{col}].astype('string').str.contains({val}, case=False, na=False, regex=False)]"
            )
        elif op == "gt":
            lines.append(f"result = result[result[{col}] > {val}]")
        elif op == "gte":
            lines.append(f"result = result[result[{col}] >= {val}]")
        elif op == "lt":
            lines.append(f"result = result[result[{col}] < {val}]")
        elif op == "lte":
            lines.append(f"result = result[result[{col}] <= {val}]")
        elif op == "in":
            lines.append(f"result = result[result[{col}].isin({val})]")
        elif op == "is_null":
            lines.append(f"result = result[result[{col}].isna()]")
        elif op == "not_null":
            lines.append(f"result = result[result[{col}].notna()]")

    intent = plan["intent"]
    if intent == "preview":
        lines.append("result = result.head(20)")
    elif intent == "filter":
        if plan.get("columns"):
            lines.append(f"result = result[{plan['columns']!r}]")
        else:
            lines.append("result = result.head(1000)")
    elif intent in {"sort", "top_n"}:
        lines.append(
            f"result = result.sort_values({plan['sort_by']!r}, ascending={plan.get('ascending', False)!r})"
        )
        lines.append(f"result = result.head({plan.get('limit', 20)})")
        if plan.get("columns"):
            lines.append(f"result = result[{plan['columns']!r}]")
    elif intent == "value_counts":
        lines.append(
            f"result = result[{plan['column']!r}].value_counts(dropna=False).head({plan.get('limit', 20)}).rename_axis({plan['column']!r}).reset_index(name='count')"
        )
    elif intent == "missing_values":
        lines.append("result = pd.DataFrame({'Column': result.columns, 'Missing values': result.isna().sum().values})")
    elif intent == "duplicates":
        lines.append("result = pd.DataFrame([{'Duplicate rows': int(result.duplicated().sum())}])")
    elif intent == "describe":
        cols = plan.get("columns")
        lines.append(f"result = result[{cols!r}].describe(include='all').transpose().reset_index()" if cols else "result = result.describe(include='all').transpose().reset_index()")
    elif intent == "correlation":
        cols = plan.get("columns")
        lines.append(f"result = result[{cols!r}].corr().reset_index()" if cols else "result = result.select_dtypes(include='number').corr().reset_index()")
    elif intent == "aggregate":
        groups = plan.get("group_by", [])
        agg = {
            item["alias"]: (item["column"], item["function"])
            for item in plan["aggregations"]
        }
        if groups:
            lines.append(f"result = result.groupby({groups!r}, dropna=False).agg(**{agg!r}).reset_index()")
        else:
            lines.append(f"# Aggregations: {json.dumps(agg)}")
            lines.append("result = pd.DataFrame([{")
            for item in plan["aggregations"]:
                lines.append(
                    f"    {item['alias']!r}: result[{item['column']!r}].{item['function']}(),"
                )
            lines.append("}])")
    elif intent == "chart":
        lines.append(
            f"# Chart request: {plan['chart_type']} using x={plan['x']!r}, y={plan.get('y')!r}"
        )
        lines.append("# The app renders this request with Plotly Express.")
    else:
        lines.append("# No executable analysis was selected.")

    return "\n".join(lines)
