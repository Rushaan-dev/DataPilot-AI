from __future__ import annotations

import numpy as np
import pandas as pd


def make_sample_sales_data(rows: int = 500, seed: int = 42) -> pd.DataFrame:
    """Create a reproducible, fictional retail dataset for the demo."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2025-01-01", periods=rows, freq="D")
    regions = np.array(["North", "South", "East", "West"])
    categories = np.array(["Technology", "Furniture", "Office Supplies"])
    products = np.array(
        ["Laptop", "Desk", "Chair", "Monitor", "Printer", "Notebook", "Headphones"]
    )
    quantity = rng.integers(1, 12, size=rows)
    price = rng.choice([12.5, 25.0, 49.0, 99.0, 199.0, 499.0, 899.0], size=rows)
    discount = rng.choice([0.0, 0.05, 0.10, 0.15, 0.20], size=rows)
    sales = quantity * price * (1 - discount)
    cost = sales * rng.uniform(0.45, 0.78, size=rows)
    df = pd.DataFrame(
        {
            "Order Date": dates,
            "Region": rng.choice(regions, size=rows),
            "Category": rng.choice(categories, size=rows),
            "Product": rng.choice(products, size=rows),
            "Quantity": quantity,
            "Unit Price": price,
            "Discount": discount,
            "Sales": np.round(sales, 2),
            "Profit": np.round(sales - cost, 2),
            "Customer Rating": np.round(rng.uniform(2.5, 5.0, size=rows), 1),
        }
    )
    # Add a small amount of missing data to demonstrate data-quality profiling.
    missing_indices = rng.choice(rows, size=max(1, rows // 100), replace=False)
    df.loc[missing_indices, "Customer Rating"] = np.nan
    return df
