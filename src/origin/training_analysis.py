"""学習履歴の可視化・過学習診断・実験保存（Python標準ライブラリのみ）。"""
from __future__ import annotations

import csv
import html
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Iterable, Mapping, Any


def _validated_history(history: Iterable[Mapping[str, Any]]) -> list[dict]:
    rows = []
    previous_epoch = 0
    for index, item in enumerate(history, start=1):
        if not isinstance(item, Mapping):
            raise TypeError(f"history row {index} must be a mapping")
        row = dict(item)
        epoch = row.get("epoch")
        if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch <= 0:
            raise ValueError("each history row needs a positive integer epoch")
        if epoch <= previous_epoch:
            raise ValueError("history epochs must be strictly increasing")
        previous_epoch = epoch
        for key in ("train_loss", "validation_loss", "learning_rate"):
            value = row.get(key)
            if value is not None and (
                not isinstance(value, (int, float)) or isinstance(value, bool)
                or not math.isfinite(value)
            ):
                raise ValueError(f"{key} must be a finite number or None")
        if row.get("train_loss") is None:
            raise ValueError("train_loss is required in every history row")
        rows.append(row)
    if not rows:
        raise ValueError("training history must not be empty")
    return rows


def analyze_overfitting(
    history: Iterable[Mapping[str, Any]],
    min_validation_increase: float = 0.0,
) -> dict[str, Any]:
    """最良Validation Loss以降にTrain Lossだけが下がり続けたかを診断する。"""
    rows = _validated_history(history)
    if (
        isinstance(min_validation_increase, bool)
        or not isinstance(min_validation_increase, (int, float))
        or not math.isfinite(min_validation_increase)
        or min_validation_increase < 0
    ):
        raise ValueError("min_validation_increase must be finite and non-negative")
    measured = [
        (index, row) for index, row in enumerate(rows)
        if row.get("validation_loss") is not None
    ]
    if not measured:
        return {
            "detected": False,
            "reason": "validation_loss_unavailable",
            "best_epoch": None,
            "best_validation_loss": None,
            "final_validation_loss": None,
            "final_train_loss": rows[-1]["train_loss"],
        }
    best_index, best_row = min(measured, key=lambda item: item[1]["validation_loss"])
    final_row = rows[-1]
    final_validation = final_row.get("validation_loss")
    validation_rise = (
        final_validation - best_row["validation_loss"]
        if final_validation is not None else 0.0
    )
    train_fell = final_row["train_loss"] < best_row["train_loss"]
    detected = (
        best_index < len(rows) - 1
        and final_validation is not None
        and validation_rise > min_validation_increase
        and train_fell
    )
    if detected:
        reason = "train_loss_fell_while_validation_loss_rose"
    elif best_index == len(rows) - 1:
        reason = "validation_best_at_final_epoch"
    else:
        reason = "no_clear_overfitting_signal"
    return {
        "detected": detected,
        "reason": reason,
        "best_epoch": best_row["epoch"],
        "best_validation_loss": best_row["validation_loss"],
        "final_validation_loss": final_validation,
        "final_train_loss": final_row["train_loss"],
        "validation_increase": validation_rise,
        "train_loss_change": final_row["train_loss"] - best_row["train_loss"],
    }


def _svg_line_chart(
    rows: list[dict],
    series: list[tuple[str, str]],
    title: str,
    output_path: Path,
) -> None:
    width, height = 900, 480
    left, right, top, bottom = 82, 35, 62, 72
    plot_width, plot_height = width - left - right, height - top - bottom
    values = [
        float(row[key]) for row in rows
        for key, _label in series if row.get(key) is not None
    ]
    if not values:
        raise ValueError(f"no numeric values available for chart: {title}")
    low, high = min(values), max(values)
    if math.isclose(low, high):
        padding = max(abs(low) * 0.1, 0.001)
    else:
        padding = (high - low) * 0.12
    low, high = low - padding, high + padding
    count = len(rows)

    def x_at(index: int) -> float:
        return left + (plot_width * index / max(1, count - 1))

    def y_at(value: float) -> float:
        return top + plot_height * (high - value) / (high - low)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{width/2}" y="32" text-anchor="middle" font-family="Arial,sans-serif" font-size="22" font-weight="bold">{html.escape(title)}</text>',
    ]
    for tick in range(5):
        value = low + (high - low) * tick / 4
        y = y_at(value)
        parts.append(f'<line x1="{left}" y1="{y:.2f}" x2="{width-right}" y2="{y:.2f}" stroke="#e5e7eb"/>')
        parts.append(f'<text x="{left-12}" y="{y+4:.2f}" text-anchor="end" font-family="Arial,sans-serif" font-size="12" fill="#374151">{value:.4g}</text>')
    parts.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{height-bottom}" stroke="#111827"/>')
    parts.append(f'<line x1="{left}" y1="{height-bottom}" x2="{width-right}" y2="{height-bottom}" stroke="#111827"/>')
    for index, row in enumerate(rows):
        if index == 0 or index == count - 1 or (count > 8 and index % max(1, count // 6) == 0):
            x = x_at(index)
            parts.append(f'<text x="{x:.2f}" y="{height-bottom+24}" text-anchor="middle" font-family="Arial,sans-serif" font-size="12" fill="#374151">{row["epoch"]}</text>')
    for series_index, (key, label) in enumerate(series):
        points = [
            f'{x_at(index):.2f},{y_at(float(row[key])):.2f}'
            for index, row in enumerate(rows) if row.get(key) is not None
        ]
        if not points:
            continue
        stroke = ("#2563eb", "#dc2626", "#059669")[series_index % 3]
        parts.append(f'<polyline fill="none" stroke="{stroke}" stroke-width="3" points="{" ".join(points)}"/>')
        for index, row in enumerate(rows):
            if row.get(key) is not None:
                x, y = x_at(index), y_at(float(row[key]))
                parts.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3.5" fill="{stroke}"/>')
        legend_x = left + series_index * 190
        parts.append(f'<line x1="{legend_x}" y1="{height-22}" x2="{legend_x+26}" y2="{height-22}" stroke="{stroke}" stroke-width="3"/>')
        parts.append(f'<text x="{legend_x+34}" y="{height-18}" font-family="Arial,sans-serif" font-size="13" fill="#111827">{html.escape(label)}</text>')
    parts.append("</svg>")
    output_path.write_text("\n".join(parts), encoding="utf-8")


def export_training_graphs(
    history: Iterable[Mapping[str, Any]],
    output_dir: str | Path = "origin_training_reports",
) -> dict[str, str]:
    """Lossと学習率のSVGグラフを出力する。ブラウザで閲覧可能。"""
    rows = _validated_history(history)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    loss_path = destination / "loss.svg"
    rate_path = destination / "learning_rate.svg"
    loss_series = [("train_loss", "Train Loss")]
    if any(row.get("validation_loss") is not None for row in rows):
        loss_series.append(("validation_loss", "Validation Loss"))
    _svg_line_chart(rows, loss_series, "ORIGIN Training Loss", loss_path)
    if any(row.get("learning_rate") is not None for row in rows):
        _svg_line_chart(
            rows, [("learning_rate", "Learning Rate")],
            "ORIGIN Learning Rate", rate_path,
        )
        rate_result = str(rate_path)
    else:
        rate_result = ""
    return {"loss": str(loss_path), "learning_rate": rate_result}


def save_experiment(
    history: Iterable[Mapping[str, Any]],
    path: str | Path,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """1回の学習を比較可能なJSON実験ファイルとして保存する。"""
    rows = _validated_history(history)
    if metadata is not None and not isinstance(metadata, Mapping):
        raise TypeError("metadata must be a mapping")
    analysis = analyze_overfitting(rows)
    validation_rows = [row for row in rows if row.get("validation_loss") is not None]
    best = min(validation_rows, key=lambda row: row["validation_loss"]) if validation_rows else None
    payload = {
        "format": "origin-training-experiment",
        "version": 1,
        "metadata": dict(metadata or {}),
        "summary": {
            "epochs": len(rows),
            "best_epoch": best["epoch"] if best else None,
            "best_validation_loss": best["validation_loss"] if best else None,
            "final_train_loss": rows[-1]["train_loss"],
            "overfitting": analysis,
        },
        "history": rows,
    }
    # Serialize before touching the destination; JSON NaN/Infinity are forbidden.
    try:
        serialized = json.dumps(
            payload, ensure_ascii=False, indent=2, allow_nan=False
        )
    except (TypeError, ValueError) as error:
        raise ValueError("experiment metadata must contain finite JSON values") from error

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=destination.parent,
            prefix=f".{destination.name}.", suffix=".tmp", delete=False,
        ) as stream:
            temporary_path = Path(stream.name)
            stream.write(serialized)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, destination)
    except Exception:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise
    return payload


def load_experiment(path: str | Path) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if (
        not isinstance(payload, dict)
        or payload.get("format") != "origin-training-experiment"
        or payload.get("version") != 1
    ):
        raise ValueError("unsupported ORIGIN experiment format")
    try:
        json.dumps(payload, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise ValueError("experiment contains non-finite or invalid JSON values") from error
    if not isinstance(payload.get("metadata"), dict):
        raise ValueError("experiment metadata must be an object")
    if not isinstance(payload.get("summary"), dict):
        raise ValueError("experiment summary must be an object")
    if not isinstance(payload.get("history"), list):
        raise ValueError("experiment history must be a list")
    payload["history"] = _validated_history(payload["history"])
    if payload["summary"].get("epochs") != len(payload["history"]):
        raise ValueError("experiment summary epoch count does not match history")
    return payload


def compare_experiments(paths: Iterable[str | Path]) -> list[dict[str, Any]]:
    """複数の実験JSONをValidation Lossの良い順に比較する。"""
    comparisons = []
    for path in paths:
        experiment = load_experiment(path)
        summary = experiment["summary"]
        comparisons.append({
            "name": experiment.get("metadata", {}).get("name", Path(path).stem),
            "path": str(path),
            "epochs": summary["epochs"],
            "best_epoch": summary["best_epoch"],
            "best_validation_loss": summary["best_validation_loss"],
            "final_train_loss": summary["final_train_loss"],
            "overfitting": summary["overfitting"]["detected"],
        })
    comparisons.sort(
        key=lambda row: (
            row["best_validation_loss"] is None,
            row["best_validation_loss"] if row["best_validation_loss"] is not None else math.inf,
        )
    )
    return comparisons


def export_history_csv(
    history: Iterable[Mapping[str, Any]],
    path: str | Path,
) -> str:
    rows = _validated_history(history)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with destination.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return str(destination)
