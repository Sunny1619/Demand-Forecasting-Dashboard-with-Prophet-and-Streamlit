import io
import os
from typing import Optional

import pandas as pd


def _read_input(source: str | io.IOBase) -> pd.DataFrame:
    """
    Read a CSV or Excel file into a DataFrame without applying any business logic.

    Parameters
    ----------
    source:
        File path or file-like object coming from Streamlit's uploader.
    """
    if isinstance(source, io.IOBase):
        # Try CSV first; fall back to Excel if parsing fails.
        try:
            return pd.read_csv(source)
        except Exception:
            source.seek(0)
            return pd.read_excel(source)

    _, ext = os.path.splitext(str(source))
    ext = ext.lower()
    if ext == ".csv":
        return pd.read_csv(source)
    if ext in {".xls", ".xlsx"}:
        return pd.read_excel(source)
    raise ValueError(f"Unsupported file type: {ext or 'unknown'}")


def preprocess_sales_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean and aggregate raw order data into Prophet-ready daily sales.

    Expected input columns (case-insensitive):
    - Order Date
    - Sales

    If the input already contains Prophet-style columns ``ds`` and ``y``,
    they will be validated and returned.

    Returns
    -------
    pd.DataFrame with columns ``ds`` (datetime) and ``y`` (float), sorted by date
    and with missing dates filled (sales=0.0).
    """
    columns = {c.lower(): c for c in df.columns}

    # Support already-prepared Prophet frames.
    if "ds" in columns and "y" in columns:
        tidy = df.rename(columns={"ds": "ds", "y": "y"}).copy()
        tidy["ds"] = pd.to_datetime(tidy["ds"], errors="coerce")
        tidy["y"] = pd.to_numeric(tidy["y"], errors="coerce")
        tidy = tidy.dropna(subset=["ds", "y"])
    else:
        order_col = columns.get("order date")
        sales_col = columns.get("sales")
        if not order_col or not sales_col:
            raise ValueError("Input must contain 'Order Date' and 'Sales' columns.")

        tidy = df[[order_col, sales_col]].copy()
        tidy[order_col] = pd.to_datetime(tidy[order_col], errors="coerce")
        tidy[sales_col] = pd.to_numeric(tidy[sales_col], errors="coerce")
        tidy = tidy.dropna(subset=[order_col, sales_col])
        tidy = tidy.groupby(order_col, as_index=False)[sales_col].sum()
        tidy = tidy.rename(columns={order_col: "ds", sales_col: "y"})

    tidy = tidy.sort_values("ds")

    if tidy.empty:
        raise ValueError("No valid rows after preprocessing.")

    full_range = pd.date_range(tidy["ds"].min(), tidy["ds"].max(), freq="D")
    tidy = (
        tidy.set_index("ds")
        .reindex(full_range)
        .rename_axis("ds")
        .reset_index()
        .fillna({"y": 0.0})
    )
    tidy["y"] = tidy["y"].astype(float)
    return tidy


def load_and_preprocess(source: str | io.IOBase) -> pd.DataFrame:
    """
    Convenience wrapper to read a data source and return a cleaned DataFrame.

    Parameters
    ----------
    source:
        File path or file-like object.
    """
    raw = _read_input(source)
    return preprocess_sales_data(raw)


def describe_dataset(df: pd.DataFrame) -> dict[str, Optional[float | int | str]]:
    """
    Compute simple health metrics for UI display.
    """
    return {
        "rows": len(df),
        "start_date": df["ds"].min(),
        "end_date": df["ds"].max(),
        "total_sales": float(df["y"].sum()),
        "avg_daily_sales": float(df["y"].mean()),
    }

