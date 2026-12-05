from pathlib import Path
import yaml
from src.data_cleaning import load_raw_data, clean_orders_and_revenue
from src.rfm_segmentation import calculate_rfm
from src.delivery_metrics import analyze_delivery_impact
from src.visualization import generate_figures


def main() -> None:
    with open("config/settings.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    processed_dir = Path(cfg["paths"]["processed_data"])
    processed_dir.mkdir(parents=True, exist_ok=True)

    dfs = load_raw_data(cfg["paths"]["raw_data"])
    _, delivered = clean_orders_and_revenue(dfs)

    rfm_df = calculate_rfm(
        delivered_orders=delivered,
        reference_date=cfg["rfm"].get("reference_date"),
    )

    delivery_df = analyze_delivery_impact(
        delivered_orders=delivered,
        reviews_df=dfs["reviews"],
    )

    rfm_df.to_csv(processed_dir / "customer_rfm.csv", index=False)
    delivery_df.to_csv(processed_dir / "orders_delivery_reviews.csv", index=False)

    fig_paths = generate_figures(
        rfm_df=rfm_df,
        delivery_df=delivery_df,
        figures_dir=cfg["paths"]["figures"],
    )

    print("Saved:", processed_dir / "customer_rfm.csv", "| rows:", len(rfm_df))
    print("Saved:", processed_dir / "orders_delivery_reviews.csv", "| rows:", len(delivery_df))
    print("Generated figures:", [str(p) for p in fig_paths])
    print("\n--- RFM Segments ---")
    print(rfm_df["segment"].value_counts())
    print("\n--- Average Review Score by Delay ---")
    print(delivery_df.groupby("is_delayed", dropna=False)["review_score"].mean().round(3))


if __name__ == "__main__":
    main()
