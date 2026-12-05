#!/usr/bin/env python3
"""Plot frozen linear-evaluation accuracy for all SSL method/batch runs."""

import json
import re
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


PROJECT_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_DIR / "results" / "linear"
OUTPUT = PROJECT_DIR / "figures" / "figure_linear_eval_all_methods_batches.png"
EXPECTED_EPOCHS = list(range(100, 1001, 100))

SERIES = (
    (
        "SimCLR, B=256",
        RESULTS_DIR,
        "b256_lr1.5_e*.json",
        "#6BAED6",
    ),
    (
        "SimSiam, B=256",
        RESULTS_DIR,
        "simsiam_b256_lr0.05_e*.json",
        "#F4A261",
    ),
    (
        "SimCLR, B=1024",
        RESULTS_DIR,
        "simclr_b1024_lr1.5_e*.json",
        "#1F77B4",
    ),
    (
        "SimSiam, B=1024",
        RESULTS_DIR,
        "simsiam_b1024_lr0.05_e*.json",
        "#D95F02",
    ),
)


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    suffix = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/{suffix}", size=size)


def center_text(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    text: str,
    used_font: ImageFont.FreeTypeFont,
    fill: str,
) -> None:
    draw.text(xy, text, font=used_font, fill=fill, anchor="ma")


def load_series(directory: Path, pattern: str) -> list[tuple[int, float]]:
    records: list[tuple[int, float]] = []
    for path in directory.glob(pattern):
        match = re.search(r"e(\d{4})$", path.stem)
        if not match:
            continue
        payload = json.loads(path.read_text())
        records.append((int(match.group(1)), 100 * payload["test_top1_accuracy"]))
    records.sort()
    epochs = [epoch for epoch, _ in records]
    if epochs != EXPECTED_EPOCHS:
        raise ValueError(f"Expected epochs {EXPECTED_EPOCHS} for {pattern}; found {epochs}")
    return records


def main() -> None:
    plotted = [(label, load_series(directory, pattern), color) for label, directory, pattern, color in SERIES]

    width, height = 3400, 1950
    left, right, top, bottom = 205, 75, 300, 210
    x0, x1 = left, width - right
    y0, y1 = top, height - bottom
    ymin, ymax = 64.0, 94.0
    plot_width, plot_height = x1 - x0, y1 - y0

    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    title_font = font(54)
    axis_font = font(40)
    tick_font = font(31)
    value_font = font(25, bold=True)
    legend_font = font(32)
    legend_title_font = font(34, bold=True)

    def ypixel(value: float) -> int:
        return round(y1 - (value - ymin) / (ymax - ymin) * plot_height)

    # Gridlines and y-axis ticks.
    for value in (64, 68, 72, 76, 80, 84, 88, 92, 94):
        y = ypixel(float(value))
        draw.line((x0, y, x1, y), fill="#D0D0D0", width=3)
        draw.text((x0 - 28, y), str(value), font=tick_font, fill="black", anchor="rm")
        draw.line((x0 - 14, y, x0, y), fill="black", width=4)

    # Group four method/batch bars at every saved pretraining epoch.
    group_spacing = plot_width / len(EXPECTED_EPOCHS)
    group_width = group_spacing * 0.82
    gap = 10
    bar_width = int((group_width - gap * (len(plotted) - 1)) / len(plotted))
    for epoch_index, epoch in enumerate(EXPECTED_EPOCHS):
        center = x0 + round((epoch_index + 0.5) * group_spacing)
        left_edge = round(center - (len(plotted) * bar_width + gap * (len(plotted) - 1)) / 2)
        for series_index, (_, records, color) in enumerate(plotted):
            accuracy = records[epoch_index][1]
            bar_left = left_edge + series_index * (bar_width + gap)
            bar_right = bar_left + bar_width
            top_y = ypixel(accuracy)
            draw.rectangle((bar_left, top_y, bar_right, y1), fill=color)
            center_text(draw, ((bar_left + bar_right) // 2, top_y - 18), f"{accuracy:.1f}", value_font, "black")
        draw.line((center, y1, center, y1 + 14), fill="black", width=4)
        center_text(draw, (center, y1 + 64), str(epoch), tick_font, "black")

    # Plot frame and labels.
    draw.rectangle((x0, y0, x1, y1), outline="black", width=4)
    center_text(
        draw,
        ((x0 + x1) // 2, 52),
        "CIFAR-10 frozen linear evaluation | SSL pretraining batch-size comparison",
        title_font,
        "black",
    )
    center_text(draw, ((x0 + x1) // 2, height - 65), "SSL pretraining epochs", axis_font, "black")

    y_label = Image.new("RGBA", (480, 65), (255, 255, 255, 0))
    ImageDraw.Draw(y_label).text(
        (240, 32), "Top-1 accuracy (%)", font=axis_font, fill="black", anchor="mm"
    )
    y_label = y_label.rotate(90, expand=True)
    image.paste(y_label, (24, y0 + (plot_height - y_label.height) // 2), y_label)

    # Two-row legend keeps all four method/batch conditions legible.
    legend_w, legend_h = 1270, 176
    legend_x = (width - legend_w) // 2
    legend_y = 112
    draw.rounded_rectangle(
        (legend_x, legend_y, legend_x + legend_w, legend_y + legend_h),
        radius=12,
        fill="white",
        outline="#D0D0D0",
        width=4,
    )
    draw.text((legend_x + 22, legend_y + 16), "SSL method / pretraining batch", font=legend_title_font, fill="black")
    for index, (label, _, color) in enumerate(plotted):
        column = index % 2
        row = index // 2
        item_x = legend_x + 30 + column * 610
        item_y = legend_y + 77 + row * 52
        draw.rectangle((item_x, item_y, item_x + 58, item_y + 25), fill=color)
        draw.text((item_x + 76, item_y + 13), label, font=legend_font, fill="black", anchor="lm")

    image.save(OUTPUT, format="PNG", optimize=True)
    print(OUTPUT)


if __name__ == "__main__":
    main()
