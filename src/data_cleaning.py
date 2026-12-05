from pathlib import Path
import pandas as pd


def load_raw_data(raw_dir: str = "data/raw") -> dict[str, pd.DataFrame]:
    raw_path = Path(raw_dir)
    files = {
        "orders": "olist_orders_dataset.csv",
        "customers": "olist_customers_dataset.csv",
        "order_items": "olist_order_items_dataset.csv",
        "payments": "olist_order_payments_dataset.csv",
        "reviews": "olist_order_reviews_dataset.csv",
    }
    return {name: pd.read_csv(raw_path / fname) for name, fname in files.items()}


def clean_orders_and_revenue(dfs: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    orders = dfs["orders"].copy()
    customers = dfs["customers"].copy()
    items = dfs["order_items"].copy()
    payments = dfs["payments"].copy()

    date_cols = [
        "order_purchase_timestamp",
        "order_approved_at",
        "order_delivered_carrier_date",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
    ]
    for col in date_cols:
        orders[col] = pd.to_datetime(orders[col], errors="coerce")

    order_payments = (
        payments.groupby("order_id", as_index=False)["payment_value"]
        .sum()
    )

    order_items_agg = (
        items.groupby("order_id", as_index=False)
        .agg(
            items_count=("order_item_id", "count"),
            products_price=("price", "sum"),
            freight_value=("freight_value", "sum"),
        )
    )

    df = (
        orders.merge(customers[["customer_id", "customer_unique_id", "customer_state"]], on="customer_id", how="left")
        .merge(order_payments, on="order_id", how="left")
        .merge(order_items_agg, on="order_id", how="left")
    )

    delivered = df[
        (df["order_status"] == "delivered")
        & (df["order_purchase_timestamp"].notna())
        & (df["customer_unique_id"].notna())
    ].copy()

    delivered["payment_value"] = delivered["payment_value"].fillna(delivered["products_price"] + delivered["freight_value"])

    return df, delivered
