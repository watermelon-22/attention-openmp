#!/usr/bin/env python3
"""Generate simple SVG plots from packaged benchmark summaries."""

from __future__ import annotations

import argparse
import csv
import html
import pathlib
import sys


ROOT = pathlib.Path(__file__).resolve().parents[1]
DEFAULT_SUMMARY = ROOT / "results" / "main_working_point_summary.csv"
DEFAULT_OUTPUT = ROOT / "results" / "figures"

COLOR_MAP = {
    "serial": "#9D755D",
    "omp_naive": "#4C78A8",
    "c1_tiling": "#F58518",
    "c2_fused_softmax": "#54A24B",
    "c3_simd": "#E45756",
    "blas_score_output": "#72B7B2",
}

LABEL_MAP = {
    "serial": "serial",
    "omp_naive": "naive",
    "c1_tiling": "C1",
    "c2_fused_softmax": "C2",
    "c3_simd": "C3",
    "blas_score_output": "BLAS",
}

STAGE_COLORS = {
    "score": "#4C78A8",
    "softmax": "#F58518",
    "output": "#54A24B",
    "total": "#9D755D",
}


def load_summary_rows(path: pathlib.Path) -> list[dict[str, str]]:
    with path.open("r", newline="") as handle:
        return list(csv.DictReader(handle))


def row_map(rows: list[dict[str, str]]) -> dict[str, dict[str, str]]:
    return {row["version"]: row for row in rows}


def float_field(row: dict[str, str], key: str) -> float:
    return float(row[key])


def ensure_output_dir(path: pathlib.Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def svg_header(width: int, height: int) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<style>',
        'text { font-family: Helvetica, Arial, sans-serif; fill: #222; }',
        '.tick { font-size: 11px; }',
        '.label { font-size: 12px; }',
        '.title { font-size: 18px; font-weight: 600; }',
        '.value { font-size: 10px; }',
        '</style>',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="white" />',
    ]


def write_svg(path: pathlib.Path, lines: list[str]) -> None:
    lines.append("</svg>")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def draw_axes(lines: list[str], left: int, top: int, plot_width: int, plot_height: int) -> None:
    x0 = left
    y0 = top + plot_height
    x1 = left + plot_width
    y1 = top
    lines.append(f'<line x1="{x0}" y1="{y0}" x2="{x1}" y2="{y0}" stroke="#444" stroke-width="1" />')
    lines.append(f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y1}" stroke="#444" stroke-width="1" />')


def draw_y_grid(lines: list[str], left: int, top: int, plot_width: int, plot_height: int,
                max_value: float, ticks: int = 4) -> None:
    if max_value <= 0.0:
        max_value = 1.0
    for index in range(ticks + 1):
        frac = index / ticks
        y = top + plot_height - frac * plot_height
        value = frac * max_value
        lines.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_width}" y2="{y:.1f}" '
            f'stroke="#dddddd" stroke-width="1" />'
        )
        lines.append(
            f'<text class="tick" x="{left - 8}" y="{y + 4:.1f}" text-anchor="end">{value:.3f}</text>'
        )


def scale_value(value: float, max_value: float, plot_height: int) -> float:
    if max_value <= 0.0:
        return 0.0
    return (value / max_value) * plot_height


def plot_ablation(rows: dict[str, dict[str, str]], output_dir: pathlib.Path) -> pathlib.Path:
    versions = ["omp_naive", "c1_tiling", "c2_fused_softmax", "c3_simd"]
    values = [float_field(rows[version], "total_median") for version in versions]
    labels = [LABEL_MAP[version] for version in versions]

    width = 760
    height = 420
    left = 80
    top = 50
    plot_width = 620
    plot_height = 280
    max_value = max(values) * 1.15
    band = plot_width / len(values)
    bar_width = band * 0.55

    lines = svg_header(width, height)
    lines.append('<text class="title" x="380" y="28" text-anchor="middle">Main Working Point Ablation</text>')
    draw_y_grid(lines, left, top, plot_width, plot_height, max_value)
    draw_axes(lines, left, top, plot_width, plot_height)

    for index, (version, label, value) in enumerate(zip(versions, labels, values)):
        bar_height = scale_value(value, max_value, plot_height)
        x = left + index * band + (band - bar_width) / 2.0
        y = top + plot_height - bar_height
        lines.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_width:.1f}" height="{bar_height:.1f}" '
            f'fill="{COLOR_MAP[version]}" />'
        )
        lines.append(f'<text class="label" x="{x + bar_width / 2:.1f}" y="{top + plot_height + 22}" text-anchor="middle">{html.escape(label)}</text>')
        lines.append(f'<text class="value" x="{x + bar_width / 2:.1f}" y="{y - 6:.1f}" text-anchor="middle">{value:.3f}</text>')

    output = output_dir / "ablation_total.svg"
    write_svg(output, lines)
    return output


def plot_stage_breakdown(rows: dict[str, dict[str, str]], output_dir: pathlib.Path) -> pathlib.Path:
    versions = ["omp_naive", "c1_tiling", "c2_fused_softmax", "c3_simd", "blas_score_output"]
    labels = [LABEL_MAP[version] for version in versions]
    score_vals = [float_field(rows[version], "score_time") for version in versions]
    softmax_vals = [float_field(rows[version], "softmax_time") for version in versions]
    output_vals = [float_field(rows[version], "output_time") for version in versions]
    totals = [a + b + c for a, b, c in zip(score_vals, softmax_vals, output_vals)]

    width = 840
    height = 440
    left = 80
    top = 50
    plot_width = 700
    plot_height = 290
    max_value = max(totals) * 1.15
    band = plot_width / len(versions)
    bar_width = band * 0.55

    lines = svg_header(width, height)
    lines.append('<text class="title" x="420" y="28" text-anchor="middle">Dominant Stage Breakdown</text>')
    draw_y_grid(lines, left, top, plot_width, plot_height, max_value)
    draw_axes(lines, left, top, plot_width, plot_height)

    for index, label in enumerate(labels):
        x = left + index * band + (band - bar_width) / 2.0
        cumulative_height = 0.0
        for stage_name, value in (
            ("score", score_vals[index]),
            ("softmax", softmax_vals[index]),
            ("output", output_vals[index]),
        ):
            stage_height = scale_value(value, max_value, plot_height)
            y = top + plot_height - cumulative_height - stage_height
            lines.append(
                f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_width:.1f}" height="{stage_height:.1f}" '
                f'fill="{STAGE_COLORS[stage_name]}" />'
            )
            cumulative_height += stage_height
        lines.append(f'<text class="label" x="{x + bar_width / 2:.1f}" y="{top + plot_height + 22}" text-anchor="middle">{html.escape(label)}</text>')
        lines.append(f'<text class="value" x="{x + bar_width / 2:.1f}" y="{top + plot_height - cumulative_height - 6:.1f}" text-anchor="middle">{totals[index]:.3f}</text>')

    legend_x = left + plot_width - 180
    legend_y = top + 10
    for offset, stage_name in enumerate(("score", "softmax", "output")):
        y = legend_y + offset * 22
        lines.append(f'<rect x="{legend_x}" y="{y}" width="14" height="14" fill="{STAGE_COLORS[stage_name]}" />')
        lines.append(f'<text class="label" x="{legend_x + 22}" y="{y + 12}">{stage_name}</text>')

    output = output_dir / "stage_breakdown.svg"
    write_svg(output, lines)
    return output


def plot_blas_vs_handwritten(rows: dict[str, dict[str, str]], output_dir: pathlib.Path) -> pathlib.Path:
    versions = ["omp_naive", "c2_fused_softmax", "c3_simd", "blas_score_output"]
    metric_names = ["total_median", "score_time", "output_time", "softmax_time"]
    metric_labels = ["total", "score", "output", "softmax"]
    width = 920
    height = 460
    left = 90
    top = 50
    plot_width = 760
    plot_height = 300

    grouped_values = {
        version: [float_field(rows[version], name) for name in metric_names]
        for version in versions
    }
    max_value = max(max(values) for values in grouped_values.values()) * 1.15
    groups = len(metric_names)
    band = plot_width / groups
    subgroup_width = band * 0.16

    lines = svg_header(width, height)
    lines.append('<text class="title" x="460" y="28" text-anchor="middle">BLAS vs Handwritten Main-Point Comparison</text>')
    draw_y_grid(lines, left, top, plot_width, plot_height, max_value)
    draw_axes(lines, left, top, plot_width, plot_height)

    for group_index, metric_label in enumerate(metric_labels):
        base_x = left + group_index * band + band * 0.12
        for version_index, version in enumerate(versions):
            value = grouped_values[version][group_index]
            bar_height = scale_value(value, max_value, plot_height)
            x = base_x + version_index * subgroup_width * 1.2
            y = top + plot_height - bar_height
            lines.append(
                f'<rect x="{x:.1f}" y="{y:.1f}" width="{subgroup_width:.1f}" height="{bar_height:.1f}" '
                f'fill="{COLOR_MAP[version]}" />'
            )
        label_center = base_x + subgroup_width * 1.8
        lines.append(f'<text class="label" x="{label_center:.1f}" y="{top + plot_height + 22}" text-anchor="middle">{metric_label}</text>')

    legend_x = left + plot_width - 200
    legend_y = top + 10
    for offset, version in enumerate(versions):
        y = legend_y + offset * 22
        lines.append(f'<rect x="{legend_x}" y="{y}" width="14" height="14" fill="{COLOR_MAP[version]}" />')
        lines.append(f'<text class="label" x="{legend_x + 22}" y="{y + 12}">{LABEL_MAP[version]}</text>')

    output = output_dir / "blas_vs_handwritten.svg"
    write_svg(output, lines)
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary-csv", default=str(DEFAULT_SUMMARY),
                        help="Packaged summary CSV to plot.")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT),
                        help="Directory for generated figures.")
    args = parser.parse_args()

    summary_csv = pathlib.Path(args.summary_csv)
    output_dir = pathlib.Path(args.output_dir)

    if not summary_csv.is_file():
        print(f"summary CSV not found: {summary_csv}", file=sys.stderr)
        return 1

    rows = row_map(load_summary_rows(summary_csv))
    required = {
        "omp_naive",
        "c1_tiling",
        "c2_fused_softmax",
        "c3_simd",
        "blas_score_output",
    }
    missing = sorted(required - set(rows))
    if missing:
        print(f"missing rows in summary CSV: {', '.join(missing)}", file=sys.stderr)
        return 1

    ensure_output_dir(output_dir)

    outputs = [
        plot_ablation(rows, output_dir),
        plot_stage_breakdown(rows, output_dir),
        plot_blas_vs_handwritten(rows, output_dir),
    ]
    for output in outputs:
        print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
