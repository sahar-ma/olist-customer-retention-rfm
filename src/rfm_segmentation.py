import pandas as pd


def calculate_rfm(delivered_orders: pd.DataFrame, reference_date: str | None = None) -> pd.DataFrame:
    df = delivered_orders.copy()

    if reference_date:
        ref_dt = pd.to_datetime(reference_date)
    else:
        ref_dt = df["order_purchase_timestamp"].max() + pd.Timedelta(days=1)

    rfm = (
        df.groupby("customer_unique_id", as_index=False)
        .agg(
            last_purchase=("order_purchase_timestamp", "max"),
            frequency=("order_id", "nunique"),
            monetary=("payment_value", "sum"),
        )
    )
    rfm["recency_days"] = (ref_dt - rfm["last_purchase"]).dt.days

    rfm["r_score"] = pd.qcut(rfm["recency_days"], q=4, labels=[4, 3, 2, 1]).astype(int)
    rfm["m_score"] = pd.qcut(rfm["monetary"].rank(method="first"), q=4, labels=[1, 2, 3, 4]).astype(int)

    rfm["f_score"] = pd.cut(
        rfm["frequency"],
        bins=[0, 1, 2, 3, 1000],
        labels=[1, 2, 3, 4],
    ).astype(int)

    def label_segment(row: pd.Series) -> str:
        if row["r_score"] >= 3 and row["f_score"] >= 2 and row["m_score"] >= 3:
            return "Champions / Loyal"
        if row["r_score"] >= 3 and row["f_score"] == 1:
            return "Recent One-Time Buyers"
        if row["r_score"] <= 2 and row["m_score"] >= 3:
            return "At-Risk High Value"
        return "Low Engagement / Hibernating"

    rfm["segment"] = rfm.apply(label_segment, axis=1)
    return rfm
