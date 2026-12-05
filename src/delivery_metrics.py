import pandas as pd


def analyze_delivery_impact(delivered_orders: pd.DataFrame, reviews_df: pd.DataFrame) -> pd.DataFrame:
    df = delivered_orders.copy()

    df["delivery_delay_days"] = (
        df["order_delivered_customer_date"] - df["order_estimated_delivery_date"]
    ).dt.days

    df["is_delayed"] = df["delivery_delay_days"] > 0

    order_reviews = (
        reviews_df.groupby("order_id", as_index=False)["review_score"]
        .mean()
    )

    merged = df.merge(order_reviews, on="order_id", how="left")
    return merged
