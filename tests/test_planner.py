import pandas as pd

from core.planner import offline_plan


def test_offline_average_selects_named_measure_and_group():
    df = pd.DataFrame({
        "Region": ["East", "West"],
        "Quantity": [2, 4],
        "Sales": [100.0, 200.0],
        "Profit": [10.0, 20.0],
    })
    plan = offline_plan("What is the average sales by region?", df)
    assert plan["intent"] == "aggregate"
    assert plan["aggregations"][0]["column"] == "Sales"
    assert plan["group_by"] == ["Region"]


def test_offline_distribution_selects_named_numeric_column():
    df = pd.DataFrame({"Sales": [1, 2, 3], "Profit": [3, 2, 1]})
    plan = offline_plan("Show the distribution of sales", df)
    assert plan["intent"] == "chart"
    assert plan["chart_type"] == "histogram"
    assert plan["x"] == "Sales"



def test_offline_missing_values_intent():
    df = pd.DataFrame({"A": [1, None], "B": ["x", "y"]})
    assert offline_plan("Which columns have missing values?", df)["intent"] == "missing_values"



def test_generate_plan_uses_gemini_header_and_parses_json(monkeypatch):
    from core import planner

    class FakeResponse:
        status_code = 200

        @staticmethod
        def json():
            return {
                "steps": [{
                    "type": "model_output",
                    "content": [{
                        "type": "text",
                        "text": '{"intent":"preview","explanation":"Preview rows"}'
                    }]
                }]
            }

    def fake_post(url, params=None, headers=None, json=None, timeout=None):
        assert url.endswith("/v1beta/interactions")
        assert headers["x-goog-api-key"] == "test-key"
        prompt = json["input"]
        assert "row_count" in prompt
        assert "PRIVATE_ROW_VALUE" not in prompt
        return FakeResponse()

    monkeypatch.setattr(planner.requests, "post", fake_post)
    profile = {
        "row_count": 2,
        "column_count": 1,
        "columns": [{"name": "A", "dtype": "int64", "missing": 0, "unique": 2}],
    }
    result = planner.generate_plan(
        "show rows", profile, "test-key",
        conversation_context=[{"question": "previous question", "intent": "preview"}],
    )
    assert result["intent"] == "preview"
