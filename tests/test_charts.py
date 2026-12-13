import pandas as pd

from core.charts import build_chart


def test_histogram_chart():
    df = pd.DataFrame({"Sales": [10, 20, 30, 40]})
    fig = build_chart(df, {
        "intent": "chart",
        "chart_type": "histogram",
        "x": "Sales",
        "y": None,
    })
    assert fig is not None
    assert len(fig.data) == 1
