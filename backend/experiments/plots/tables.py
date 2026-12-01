"""Render slide-ready table images used by the plotting command."""

import matplotlib.pyplot as plt


def save_table(rows, columns, title, path):
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.axis("off")
    ax.set_title(title, fontsize=18, pad=18)
    table = ax.table(cellText=rows, colLabels=columns, cellLoc="center",
                     colWidths=[.40, .30, .30], bbox=[0, .03, 1, .92])
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    for (row, column), cell in table.get_celld().items():
        cell.set_edgecolor("#d1d5db")
        if row == 0:
            cell.set_facecolor("#17365d")
            cell.set_text_props(color="white", weight="bold")
        else:
            cell.set_facecolor("#eef3f8" if row % 2 else "white")
            if column == 0:
                cell.set_text_props(ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
