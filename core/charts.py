from __future__ import annotations

import pandas as pd
import plotly.express as px


def build_chart(df: pd.DataFrame, plan: dict):
    chart_type = plan["chart_type"]
    x = plan["x"]
    y = plan.get("y")

    if df.empty:
        raise ValueError("There is no data to plot after applying the filters.")

    if chart_type == "histogram":
        return px.histogram(df, x=x, title=f"Distribution of {x}", template="plotly_white")

    if chart_type == "pie":
        if y:
            return px.pie(df, names=x, values=y, title=f"{y} by {x}", template="plotly_white")
        counts = df[x].value_counts(dropna=False).head(20).rename_axis(x).reset_index(name="count")
        return px.pie(counts, names=x, values="count", title=f"Distribution of {x}", template="plotly_white")

    if chart_type == "bar":
        if y:
            return px.bar(df, x=x, y=y, title=f"{y} by {x}", template="plotly_white")
        counts = df[x].value_counts(dropna=False).head(30).rename_axis(x).reset_index(name="count")
        return px.bar(counts, x=x, y="count", title=f"Count by {x}", template="plotly_white")

    if chart_type == "line":
        return px.line(df, x=x, y=y, title=f"{y} over {x}", template="plotly_white")

    if chart_type == "scatter":
        return px.scatter(df, x=x, y=y, title=f"{y} vs {x}", template="plotly_white")

    if chart_type == "box":
        return px.box(df, x=x, y=y, title=f"Distribution of {y} by {x}", template="plotly_white")

    raise ValueError(f"Unsupported chart type: {chart_type}")
