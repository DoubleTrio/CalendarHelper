"""Plot saved evaluation scores without making model requests."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter
import pandas as pd
import seaborn as sns


from .tables import save_table


def create_plots(summary: Path):
    data = pd.read_csv(summary)
    data["release_date"] = pd.to_datetime(data["release_date"], errors="coerce")
    output = summary.parent / "plots"
    output.mkdir(exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    palette = {
        "Anthropic": "#D97757",  # Warm Claude orange.
        "OpenAI": "#10A37F",     # ChatGPT green.
        "Google": "#4285F4",     # Google/Gemini blue.
        "Meta": "#8B5CF6",       # Purple, distinct from Gemini blue.
    }

    ranked = data.sort_values("correctness_percent", ascending=False)
    fig, ax = plt.subplots(figsize=(11, 6))
    sns.barplot(data=ranked, x="correctness_percent", y="model", hue="provider",
                palette=palette, dodge=False, ax=ax)
    for position, (_, row) in enumerate(ranked.iterrows()):
        ax.text(min(row["correctness_percent"] + 1, 102), position,
                f"{row['correctness_percent']:.1f}% ({int(row['matches'])}/{int(row['requests'])})",
                va="center", fontsize=10)
    ax.set(xlim=(0, 118), xlabel="Correctness (%)", ylabel="",
           title="Scheduling correctness by model", xticks=[0, 20, 40, 60, 80, 100])
    ax.legend(title="Provider", loc="lower right")
    fig.tight_layout()
    fig.savefig(output / "correctness.png", dpi=180)
    plt.close(fig)

    dated = data.dropna(subset=["release_date"]).sort_values("release_date")
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.scatterplot(data=dated, x="release_date", y="correctness_percent", hue="provider",
                    palette=palette, s=110, ax=ax)
    label_offsets = {
        "Gemini 3.1 Flash-Lite": (-130, 22),
        "GPT-5.4 mini": (-125, -10),
        "Claude Opus 4.8": (15, -35),
        "Claude Sonnet 4.6": (-130, -30),
        "GPT-5.6 Luna": (10, 15),
    }
    for _, row in dated.iterrows():
        ax.annotate(row["model"], (row["release_date"], row["correctness_percent"]),
                    xytext=label_offsets.get(row["model"], (7, 10)),
                    textcoords="offset points", fontsize=9,
                    arrowprops=dict(arrowstyle="-", color="#9ca3af", lw=.7))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.set(ylim=(-8, 110), xlabel="First public release date", ylabel="Correctness (%)",
           title="Model release date and scheduling correctness")
    ax.margins(x=.17)
    ax.legend(title="Provider", loc="lower right")
    fig.tight_layout()
    fig.savefig(output / "release_date.png", dpi=180)
    plt.close(fig)

    # Keep the same model order in both timing charts for easy comparison.
    timed = data.sort_values("total_seconds")
    for column, divisor, title, xlabel, filename in [
        ("total_seconds", 60, "Total evaluation time by model", "Total time (minutes)", "total_time.png"),
        ("average_seconds", 1, "Average evaluation time per request", "Average time (seconds)", "average_time.png"),
    ]:
        values = timed.assign(plot_time=timed[column] / divisor)
        fig, ax = plt.subplots(figsize=(11, 6))
        sns.barplot(data=values, x="plot_time", y="model", hue="provider",
                    palette=palette, dodge=False, ax=ax)
        maximum = max(values["plot_time"].max(), .01)
        for position, value in enumerate(values["plot_time"]):
            ax.text(value + maximum * .015, position, f"{value:.2f}",
                    va="center", fontsize=10)
        ax.set(xlim=(0, maximum * 1.18), xlabel=xlabel, ylabel="", title=title)
        ax.legend(title="Provider", loc="upper right")
        fig.tight_layout()
        fig.savefig(output / filename, dpi=180)
        plt.close(fig)
    costs = data.sort_values("estimated_cost_usd", na_position="last")
    tokens = costs.melt(id_vars=["model"], value_vars=["input_tokens", "output_tokens"],
                        var_name="direction", value_name="tokens")
    tokens["direction"] = tokens["direction"].map({"input_tokens": "Input", "output_tokens": "Output"})
    tokens["thousands"] = tokens["tokens"] / 1000
    fig, ax = plt.subplots(figsize=(11, 6))
    sns.barplot(data=tokens, x="thousands", y="model", hue="direction",
                order=costs["model"].tolist(),
                palette={"Input": "#2457A7", "Output": "#80B6F4"}, ax=ax)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f", padding=4, fontsize=9)
    ax.set(xlabel="Reported tokens (thousands)", ylabel="", title="Input and output token usage by model")
    ax.set_xlim(0, max(tokens["thousands"].max(), .01) * 1.18)
    ax.legend(title="Tokens", loc="upper right")
    fig.tight_layout()
    fig.savefig(output / "token_usage.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 6))
    sns.barplot(data=costs, x="estimated_cost_usd", y="model", hue="provider",
                order=costs["model"].tolist(), palette=palette, dodge=False, ax=ax)
    maximum = max(costs["estimated_cost_usd"].max(), .01)
    for position, (_, row) in enumerate(costs.iterrows()):
        value = row["estimated_cost_usd"]
        partial = row["costed_requests"] < row["requests"]
        label = "Unavailable" if pd.isna(value) else f"${value:.2f}" + (" (partial)" if partial else "")
        ax.text((0 if pd.isna(value) else value) + maximum * .015, position,
                label, va="center", fontsize=10)
    ax.set(xlim=(0, maximum * 1.3), xlabel="Estimated total cost (USD)", ylabel="",
           title="Estimated evaluation cost by model")
    ax.xaxis.set_major_formatter(StrMethodFormatter("${x:.2f}"))
    ax.legend(title="Provider", loc="upper right")
    fig.tight_layout()
    fig.savefig(output / "dollar_cost.png", dpi=180)
    plt.close(fig)

    def dollars(value):
        return "Unavailable" if pd.isna(value) else f"${value:g}"

    pricing_rows = [[row["model"], dollars(row["input_price_usd_per_million"]),
                     dollars(row["output_price_usd_per_million"])] for _, row in data.iterrows()]
    save_table(pricing_rows, ["Model", "Input cost / 1M tokens", "Output cost / 1M tokens"],
               "Token pricing (USD per 1 million tokens)", output / "token_pricing_table.png")
    output_rows = [[row["model"], "Unavailable" if pd.isna(row["output_tokens"]) else f"{row['output_tokens']:,.0f}",
                    f"{int(row['usage_requests'])} / {int(row['requests'])}"] for _, row in data.iterrows()]
    save_table(output_rows, ["Model", "Total output tokens", "Requests with token usage"],
               "Reported output tokens across evaluation requests", output / "output_tokens_table.png")
    return output
