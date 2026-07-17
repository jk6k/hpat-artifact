from __future__ import annotations

import pathlib
from typing import Any


PALETTE = [
    (45, 92, 161),
    (214, 124, 42),
    (64, 145, 108),
    (143, 86, 153),
    (191, 69, 69),
    (82, 128, 143),
    (226, 169, 58),
    (92, 92, 92),
    (122, 161, 71),
    (95, 111, 176),
]


def _pil():
    from PIL import Image, ImageDraw, ImageFont  # type: ignore

    return Image, ImageDraw, ImageFont


def _font(size: int = 12):
    _, _, ImageFont = _pil()
    try:
        return ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", size)
    except Exception:
        return ImageFont.load_default()


def _text(draw: Any, xy: tuple[int, int], text: str, fill=(30, 30, 30), size: int = 12, anchor: str | None = None) -> None:
    draw.text(xy, text, fill=fill, font=_font(size), anchor=anchor)


def _save(path: pathlib.Path, image: Any) -> pathlib.Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)
    return path


def grouped_metric_panels(
    path: pathlib.Path,
    rows: list[dict[str, Any]],
    *,
    title: str,
    group_key: str,
    series_key: str,
    metric_key: str,
    value_key: str,
    unit_key: str,
) -> pathlib.Path:
    Image, ImageDraw, _ = _pil()
    image = Image.new("RGB", (1800, 850), "white")
    draw = ImageDraw.Draw(image)
    _text(draw, (60, 28), title, size=26)
    metrics = []
    for row in rows:
        if row[metric_key] not in metrics:
            metrics.append(row[metric_key])
    groups = []
    for row in rows:
        if row[group_key] not in groups:
            groups.append(row[group_key])
    series = []
    for row in rows:
        if row[series_key] not in series:
            series.append(row[series_key])
    panel_w = 540
    panel_h = 540
    start_x = 70
    top = 105
    for p, metric in enumerate(metrics[:3]):
        x0 = start_x + p * (panel_w + 35)
        y0 = top
        data = [row for row in rows if row[metric_key] == metric]
        max_v = max(float(row[value_key]) for row in data) if data else 1.0
        _text(draw, (x0, y0 - 28), f"{metric} ({data[0][unit_key] if data else ''})", size=18)
        draw.line((x0 + 55, y0, x0 + 55, y0 + panel_h), fill=(80, 80, 80), width=2)
        draw.line((x0 + 55, y0 + panel_h, x0 + panel_w, y0 + panel_h), fill=(80, 80, 80), width=2)
        for tick in range(5):
            val = max_v * tick / 4.0
            y = y0 + panel_h - int(panel_h * tick / 4.0)
            draw.line((x0 + 50, y, x0 + panel_w, y), fill=(230, 230, 230), width=1)
            _text(draw, (x0 + 4, y - 7), f"{val:.1f}", size=10)
        group_space = (panel_w - 85) / max(len(groups), 1)
        bar_w = max(16, int(group_space / (len(series) + 1)))
        for gi, group in enumerate(groups):
            gx = int(x0 + 70 + gi * group_space)
            _text(draw, (gx + int(group_space / 2) - 26, y0 + panel_h + 12), group.replace("MobileViT-", ""), size=11)
            for si, name in enumerate(series):
                match = [row for row in data if row[group_key] == group and row[series_key] == name]
                if not match:
                    continue
                value = float(match[0][value_key])
                h = int(panel_h * value / max_v) if max_v else 0
                bx = gx + si * bar_w
                color = PALETTE[si % len(PALETTE)]
                draw.rectangle((bx, y0 + panel_h - h, bx + bar_w - 2, y0 + panel_h), fill=color)
        for si, name in enumerate(series):
            lx = x0 + 65 + si * 150
            ly = y0 + panel_h + 55
            draw.rectangle((lx, ly, lx + 18, ly + 12), fill=PALETTE[si % len(PALETTE)])
            _text(draw, (lx + 24, ly - 2), name[:20], size=11)
    return _save(path, image)


def stacked_bar(
    path: pathlib.Path,
    rows: list[dict[str, Any]],
    *,
    title: str,
    group_key: str,
    stack_key: str,
    value_key: str,
    ylabel: str,
    max_stacks: int = 10,
) -> pathlib.Path:
    Image, ImageDraw, _ = _pil()
    image = Image.new("RGB", (1500, 900), "white")
    draw = ImageDraw.Draw(image)
    _text(draw, (60, 28), title, size=26)
    groups = []
    stacks = []
    for row in rows:
        if row[group_key] not in groups:
            groups.append(row[group_key])
        if row[stack_key] not in stacks:
            stacks.append(row[stack_key])
    stacks = stacks[:max_stacks]
    totals = {
        group: sum(float(row[value_key]) for row in rows if row[group_key] == group and row[stack_key] in stacks)
        for group in groups
    }
    max_total = max(totals.values()) if totals else 1.0
    x0, y0, w, h = 110, 100, 1040, 610
    draw.line((x0, y0, x0, y0 + h), fill=(80, 80, 80), width=2)
    draw.line((x0, y0 + h, x0 + w, y0 + h), fill=(80, 80, 80), width=2)
    _text(draw, (22, y0 + 260), ylabel, size=14)
    for tick in range(6):
        val = max_total * tick / 5.0
        y = y0 + h - int(h * tick / 5.0)
        draw.line((x0 - 5, y, x0 + w, y), fill=(230, 230, 230), width=1)
        _text(draw, (x0 - 76, y - 7), f"{val:.1f}", size=11)
    bar_space = w / max(len(groups), 1)
    bar_w = min(170, int(bar_space * 0.55))
    for gi, group in enumerate(groups):
        bx = int(x0 + gi * bar_space + (bar_space - bar_w) / 2)
        base = y0 + h
        for si, stack in enumerate(stacks):
            value = sum(float(row[value_key]) for row in rows if row[group_key] == group and row[stack_key] == stack)
            seg_h = int(h * value / max_total) if max_total else 0
            draw.rectangle((bx, base - seg_h, bx + bar_w, base), fill=PALETTE[si % len(PALETTE)])
            base -= seg_h
        _text(draw, (bx - 5, y0 + h + 16), str(group).replace("MobileViT-", ""), size=13)
    lx = 1190
    ly = 110
    for si, stack in enumerate(stacks):
        draw.rectangle((lx, ly + si * 32, lx + 20, ly + 14 + si * 32), fill=PALETTE[si % len(PALETTE)])
        _text(draw, (lx + 28, ly - 2 + si * 32), str(stack)[:34], size=12)
    return _save(path, image)


def line_panel(
    path: pathlib.Path,
    rows: list[dict[str, Any]],
    *,
    title: str,
    x_key: str,
    y_key: str,
    series_key: str,
    panel_key: str | None = None,
    ylabel: str = "",
    xlabel: str = "",
) -> pathlib.Path:
    Image, ImageDraw, _ = _pil()
    image = Image.new("RGB", (1600, 900), "white")
    draw = ImageDraw.Draw(image)
    _text(draw, (60, 28), title, size=26)
    panels = []
    if panel_key:
        for row in rows:
            if row[panel_key] not in panels:
                panels.append(row[panel_key])
    else:
        panels = ["all"]
    panels = panels[:4]
    cols = 2
    panel_w, panel_h = 680, 310
    for pi, panel in enumerate(panels):
        px = 85 + (pi % cols) * 760
        py = 105 + (pi // cols) * 380
        data = [row for row in rows if not panel_key or row[panel_key] == panel]
        xs = sorted({float(row[x_key]) for row in data})
        ys = [float(row[y_key]) for row in data]
        max_y = max(ys) if ys else 1.0
        min_x, max_x = (min(xs), max(xs)) if xs else (0.0, 1.0)
        if max_x == min_x:
            max_x = min_x + 1.0
        _text(draw, (px, py - 25), str(panel), size=17)
        draw.line((px + 50, py, px + 50, py + panel_h), fill=(80, 80, 80), width=2)
        draw.line((px + 50, py + panel_h, px + panel_w, py + panel_h), fill=(80, 80, 80), width=2)
        _text(draw, (px - 15, py + 120), ylabel, size=12)
        for tick in range(5):
            y_val = max_y * tick / 4.0
            y = py + panel_h - int(y_val / max_y * (panel_h - 20)) if max_y else py + panel_h
            draw.line((px + 45, y, px + panel_w, y), fill=(235, 235, 235), width=1)
            _text(draw, (px + 4, y - 7), f"{y_val:.2f}", size=10)
        for tick in range(5):
            x_val = min_x + (max_x - min_x) * tick / 4.0
            x = px + 50 + int((x_val - min_x) / (max_x - min_x) * (panel_w - 70))
            draw.line((x, py + panel_h, x, py + panel_h + 5), fill=(80, 80, 80), width=1)
            _text(draw, (x - 12, py + panel_h + 10), f"{x_val:.1f}", size=10)
        if xlabel:
            _text(draw, (px + int(panel_w * 0.36), py + panel_h + 42), xlabel, size=12)
        series = []
        for row in data:
            if row[series_key] not in series:
                series.append(row[series_key])
        for si, series_name in enumerate(series[:6]):
            points = sorted([row for row in data if row[series_key] == series_name], key=lambda r: float(r[x_key]))
            coords = []
            for row in points:
                x = px + 50 + int((float(row[x_key]) - min_x) / (max_x - min_x) * (panel_w - 70))
                y = py + panel_h - int(float(row[y_key]) / max_y * (panel_h - 20)) if max_y else py + panel_h
                coords.append((x, y))
            if len(coords) > 1:
                draw.line(coords, fill=PALETTE[si % len(PALETTE)], width=3)
            for x, y in coords:
                draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=PALETTE[si % len(PALETTE)])
        for si, series_name in enumerate(series[:4]):
            lx = px + 60 + si * 145
            ly = py + panel_h + 20
            draw.rectangle((lx, ly, lx + 16, ly + 12), fill=PALETTE[si % len(PALETTE)])
            _text(draw, (lx + 22, ly - 2), str(series_name)[:16], size=10)
    return _save(path, image)


def horizontal_grouped_bar(
    path: pathlib.Path,
    rows: list[dict[str, Any]],
    *,
    title: str,
    group_key: str,
    series_key: str,
    value_key: str,
    xlabel: str,
) -> pathlib.Path:
    Image, ImageDraw, _ = _pil()
    image = Image.new("RGB", (1500, 900), "white")
    draw = ImageDraw.Draw(image)
    _text(draw, (60, 28), title, size=26)
    groups = []
    series = []
    for row in rows:
        if row[group_key] not in groups:
            groups.append(row[group_key])
        if row[series_key] not in series:
            series.append(row[series_key])
    max_v = max(float(row[value_key]) for row in rows) if rows else 1.0
    x0, y0, w = 330, 110, 900
    row_h = max(58, int(620 / max(len(groups), 1)))
    bar_h = max(10, int(row_h / (len(series) + 1)))
    draw.line((x0, y0 - 15, x0, y0 + row_h * len(groups)), fill=(80, 80, 80), width=2)
    draw.line((x0, y0 + row_h * len(groups), x0 + w, y0 + row_h * len(groups)), fill=(80, 80, 80), width=2)
    for tick in range(6):
        x = x0 + int(w * tick / 5.0)
        val = max_v * tick / 5.0
        draw.line((x, y0 - 15, x, y0 + row_h * len(groups)), fill=(232, 232, 232), width=1)
        _text(draw, (x - 14, y0 + row_h * len(groups) + 10), f"{val:.3f}", size=10)
    _text(draw, (x0 + int(w * 0.38), y0 + row_h * len(groups) + 44), xlabel, size=14)
    for gi, group in enumerate(groups):
        gy = y0 + gi * row_h
        _text(draw, (55, gy + int(row_h / 2) - 8), str(group)[:35], size=13)
        for si, name in enumerate(series):
            match = [row for row in rows if row[group_key] == group and row[series_key] == name]
            if not match:
                continue
            value = float(match[0][value_key])
            bw = int(w * value / max_v) if max_v else 0
            by = gy + 8 + si * bar_h
            draw.rectangle((x0, by, x0 + bw, by + bar_h - 3), fill=PALETTE[si % len(PALETTE)])
    lx, ly = 1260, 115
    for si, name in enumerate(series):
        draw.rectangle((lx, ly + si * 34, lx + 20, ly + 14 + si * 34), fill=PALETTE[si % len(PALETTE)])
        _text(draw, (lx + 28, ly - 2 + si * 34), str(name)[:24], size=12)
    return _save(path, image)
