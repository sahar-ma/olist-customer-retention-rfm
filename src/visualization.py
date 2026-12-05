from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd


def generate_figures(
    rfm_df: pd.DataFrame,
    delivery_df: pd.DataFrame,
    figures_dir: str = "reports/figures",
) -> list[Path]:
    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []

    plt.style.use("seaborn-v0_8-whitegrid")

    # 1. نمودار میله‌ای تعداد مشتریان در هر سگمنت RFM
    seg_counts = rfm_df["segment"].value_counts().sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    bars = ax.barh(seg_counts.index, seg_counts.values, color="#4C78A8")
    ax.set_title("Customer Count by RFM Segment", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Number of Unique Customers")
    ax.set_ylabel("RFM Segment")
    for bar in bars:
        w = bar.get_width()
        ax.text(w + 600, bar.get_y() + bar.get_height() / 2, f"{int(w):,}", va="center", fontsize=9)
    plt.tight_layout()
    p1 = out_dir / "rfm_segments_bar.png"
    fig.savefig(p1, dpi=200)
    plt.close(fig)
    saved_paths.append(p1)

    # 2. نمودار میله‌ای میانگین امتیاز نظرات بر اساس وضعیت تأخیر ارسال
    delay_summary = (
        delivery_df.dropna(subset=["review_score"])
        .groupby("is_delayed")["review_score"]
        .mean()
        .rename(index={False: "On-Time / Early", True: "Delayed"})
    )
    fig, ax = plt.subplots(figsize=(7, 4.5))
    colors = ["#59A14F", "#E15759"]
    bars = ax.bar(delay_summary.index, delay_summary.values, color=colors, width=0.5)
    ax.set_ylim(0, 5.2)
    ax.set_title("Average Review Score: On-Time vs. Delayed Orders", fontsize=13, fontweight="bold", pad=12)
    ax.set_ylabel("Average Review Score (1 to 5)")
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.12, f"{h:.2f}", ha="center", fontsize=10, fontweight="bold")
    plt.tight_layout()
    p2 = out_dir / "delivery_delay_review_score.png"
    fig.savefig(p2, dpi=200)
    plt.close(fig)
    saved_paths.append(p2)

    return saved_paths
