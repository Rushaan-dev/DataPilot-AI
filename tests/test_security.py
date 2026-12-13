import pytest

from core.security import PlanValidationError, validate_plan


COLUMNS = ["Region", "Sales", "Profit", "Product"]


def test_valid_aggregate_plan():
    plan = validate_plan(
        {
            "intent": "aggregate",
            "group_by": ["Region"],
            "aggregations": [
                {"column": "Sales", "function": "sum", "alias": "total_sales"}
            ],
        },
        COLUMNS,
    )
    assert plan["intent"] == "aggregate"
    assert plan["group_by"] == ["Region"]


def test_unknown_column_is_rejected():
    with pytest.raises(PlanValidationError):
        validate_plan(
            {
                "intent": "sort",
                "sort_by": "SecretColumn",
                "ascending": False,
                "limit": 10,
            },
            COLUMNS,
        )


def test_unsupported_intent_is_rejected():
    with pytest.raises(PlanValidationError):
        validate_plan({"intent": "run_python"}, COLUMNS)


def test_invalid_filter_operator_is_rejected():
    with pytest.raises(PlanValidationError):
        validate_plan(
            {
                "intent": "filter",
                "filters": [
                    {"column": "Sales", "operator": "delete", "value": 1}
                ],
            },
            COLUMNS,
        )


def test_chart_requires_valid_columns():
    with pytest.raises(PlanValidationError):
        validate_plan(
            {"intent": "chart", "chart_type": "scatter", "x": "Region"},
            COLUMNS,
        )
