from __future__ import annotations

from typing import Any


ALLOWED_INTENTS = {
    "preview", "describe", "aggregate", "filter", "sort",
    "top_n", "value_counts", "correlation", "missing_values",
    "duplicates", "chart", "unknown",
}
ALLOWED_FILTERS = {
    "equals", "not_equals", "contains", "gt", "gte", "lt", "lte",
    "in", "is_null", "not_null",
}
ALLOWED_AGGREGATIONS = {
    "sum", "mean", "median", "min", "max", "count", "nunique", "std",
}
ALLOWED_CHARTS = {"bar", "line", "scatter", "histogram", "box", "pie"}


class PlanValidationError(ValueError):
    """Raised when an AI-generated analysis plan is not allowed."""


def _require_column(column: Any, columns: set[str], field: str) -> str:
    if not isinstance(column, str) or column not in columns:
        raise PlanValidationError(f"Unknown or invalid column in '{field}': {column!r}")
    return column


def validate_plan(raw_plan: dict, available_columns: list[str]) -> dict:
    """
    Validate and normalize a structured analysis plan.
    No generated Python is executed. Only allowlisted operations reach the engine.
    """
    if not isinstance(raw_plan, dict):
        raise PlanValidationError("The AI response was not a JSON object.")

    columns = {str(c) for c in available_columns}
    intent = raw_plan.get("intent")
    if intent not in ALLOWED_INTENTS:
        raise PlanValidationError(f"Unsupported analysis intent: {intent!r}")

    plan = {
        "intent": intent,
        "explanation": str(raw_plan.get("explanation", ""))[:1000],
        "filters": [],
    }

    raw_filters = raw_plan.get("filters", [])
    if raw_filters is None:
        raw_filters = []
    if not isinstance(raw_filters, list) or len(raw_filters) > 10:
        raise PlanValidationError("A maximum of 10 valid filters is supported.")

    for item in raw_filters:
        if not isinstance(item, dict):
            raise PlanValidationError("Each filter must be an object.")
        column = _require_column(item.get("column"), columns, "filters.column")
        operator = item.get("operator")
        if operator not in ALLOWED_FILTERS:
            raise PlanValidationError(f"Unsupported filter operator: {operator!r}")
        value = item.get("value")
        if operator == "in" and not isinstance(value, list):
            raise PlanValidationError("The 'in' filter requires a list of values.")
        if isinstance(value, str) and len(value) > 500:
            raise PlanValidationError("Filter text is too long.")
        plan["filters"].append(
            {"column": column, "operator": operator, "value": value}
        )

    if intent in {"preview", "unknown"}:
        return plan

    if intent in {"filter", "sort", "top_n"}:
        requested = raw_plan.get("columns", [])
        if requested:
            if not isinstance(requested, list):
                raise PlanValidationError("'columns' must be a list.")
            plan["columns"] = [
                _require_column(c, columns, "columns") for c in requested[:50]
            ]

    if intent == "describe":
        requested = raw_plan.get("columns", [])
        if requested:
            if not isinstance(requested, list):
                raise PlanValidationError("'columns' must be a list.")
            plan["columns"] = [
                _require_column(c, columns, "columns") for c in requested[:50]
            ]

    if intent == "aggregate":
        group_by = raw_plan.get("group_by", [])
        aggregations = raw_plan.get("aggregations", [])
        if not isinstance(group_by, list) or len(group_by) > 10:
            raise PlanValidationError("'group_by' must be a list of up to 10 columns.")
        if not isinstance(aggregations, list) or not 1 <= len(aggregations) <= 10:
            raise PlanValidationError("Provide between 1 and 10 aggregations.")
        plan["group_by"] = [
            _require_column(c, columns, "group_by") for c in group_by
        ]
        plan["aggregations"] = []
        for agg in aggregations:
            if not isinstance(agg, dict):
                raise PlanValidationError("Each aggregation must be an object.")
            col = _require_column(agg.get("column"), columns, "aggregations.column")
            func = agg.get("function")
            if func not in ALLOWED_AGGREGATIONS:
                raise PlanValidationError(f"Unsupported aggregation: {func!r}")
            alias = agg.get("alias")
            if not isinstance(alias, str) or not alias.strip():
                alias = f"{col}_{func}"
            plan["aggregations"].append(
                {"column": col, "function": func, "alias": alias[:80]}
            )

    if intent in {"sort", "top_n"}:
        plan["sort_by"] = _require_column(
            raw_plan.get("sort_by"), columns, "sort_by"
        )
        plan["ascending"] = bool(raw_plan.get("ascending", False))
        plan["limit"] = _safe_limit(raw_plan.get("limit", 20))

    if intent == "value_counts":
        plan["column"] = _require_column(raw_plan.get("column"), columns, "column")
        plan["limit"] = _safe_limit(raw_plan.get("limit", 20))

    if intent == "correlation":
        requested = raw_plan.get("columns", [])
        if requested:
            if not isinstance(requested, list):
                raise PlanValidationError("'columns' must be a list.")
            plan["columns"] = [
                _require_column(c, columns, "columns") for c in requested[:50]
            ]

    if intent == "chart":
        chart_type = raw_plan.get("chart_type")
        if chart_type not in ALLOWED_CHARTS:
            raise PlanValidationError(f"Unsupported chart type: {chart_type!r}")
        x = _require_column(raw_plan.get("x"), columns, "chart.x")
        y = raw_plan.get("y")
        if y not in (None, ""):
            y = _require_column(y, columns, "chart.y")
        else:
            y = None
        if chart_type in {"scatter", "line", "box"} and y is None:
            raise PlanValidationError(f"A {chart_type} chart requires both x and y.")
        if chart_type == "histogram" and y is not None:
            # Histogram uses x only; ignore an unnecessary y value.
            y = None
        plan.update(
            {
                "chart_type": chart_type,
                "x": x,
                "y": y,
                "limit": _safe_limit(raw_plan.get("limit", 1000)),
            }
        )

    return plan


def _safe_limit(value: Any) -> int:
    try:
        limit = int(value)
    except (TypeError, ValueError):
        limit = 20
    return max(1, min(limit, 1000))
