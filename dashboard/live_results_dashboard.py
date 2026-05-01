from __future__ import annotations

import argparse
import csv
import html
import json
import os
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import quote

try:
    import torch
except ImportError:  # pragma: no cover - optional at import time
    torch = None

try:
    import yaml
except ImportError:  # pragma: no cover - optional at import time
    yaml = None


DEFAULT_DATASET_ORDER = ["omniglot", "fc100", "miniimagenet", "cifarfs"]


@dataclass
class RunRecord:
    dataset: str
    method: str
    backbone: str
    run_name: str
    run_path: Path
    status: str
    device: str | None
    num_episodes: int | None
    current_episode: int | None
    best_val_accuracy: float | None
    shot_1_mean: float | None
    shot_1_ci95: float | None
    shot_5_mean: float | None
    shot_5_ci95: float | None
    updated_at: str | None

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.dataset, self.method, self.backbone)

    @property
    def progress_ratio(self) -> float | None:
        if not self.current_episode or not self.num_episodes:
            return None
        if self.num_episodes <= 0:
            return None
        return max(0.0, min(1.0, self.current_episode / self.num_episodes))


def find_workspace_root() -> Path:
    candidates = [Path.cwd(), *Path.cwd().parents]
    for candidate in candidates:
        if (candidate / "new_system").is_dir():
            return candidate
    raise RuntimeError("Could not find workspace root.")


def load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    if yaml is None:
        return {}
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    return data if isinstance(data, dict) else {}


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    return data if isinstance(data, dict) else {}


def load_checkpoint_metadata(path: Path) -> dict[str, Any]:
    if not path.exists() or torch is None:
        return {}
    checkpoint = torch.load(path, map_location="cpu")
    if not isinstance(checkpoint, dict):
        return {}
    metadata: dict[str, Any] = {}
    for key in ("episode", "best_val_accuracy"):
        if key in checkpoint:
            metadata[key] = checkpoint[key]
    return metadata


def read_last_training_log_episode(path: Path) -> int | None:
    if not path.exists():
        return None
    last_episode: int | None = None
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            episode_value = row.get("episode")
            if not episode_value:
                continue
            try:
                last_episode = int(float(episode_value))
            except ValueError:
                continue
    return last_episode


def parse_run(run_dir: Path) -> RunRecord | None:
    try:
        dataset, method, backbone, run_name = run_dir.parts[-4:]
    except ValueError:
        return None

    metrics_path = run_dir / "metrics.json"
    config_path = run_dir / "config_used.yaml"
    checkpoint_path = run_dir / "checkpoints" / "last_model.pt"
    training_log_path = run_dir / "training_log.csv"

    metrics = load_json(metrics_path)
    config = load_yaml(config_path)
    checkpoint = load_checkpoint_metadata(checkpoint_path)

    training = metrics.get("training", {}) if isinstance(metrics.get("training"), dict) else {}
    tests = metrics.get("test", {}) if isinstance(metrics.get("test"), dict) else {}

    num_episodes = (
        training.get("num_episodes")
        or (((config.get("training") or {}) if isinstance(config.get("training"), dict) else {}).get("num_episodes"))
    )
    current_episode = checkpoint.get("episode") or read_last_training_log_episode(training_log_path)
    best_val_accuracy = checkpoint.get("best_val_accuracy")
    if best_val_accuracy is None:
        best_val_accuracy = training.get("best_val_accuracy")

    shot_1 = tests.get("5way_1shot", {}) if isinstance(tests.get("5way_1shot"), dict) else {}
    shot_5 = tests.get("5way_5shot", {}) if isinstance(tests.get("5way_5shot"), dict) else {}

    device = training.get("device")
    if device is None:
        device = (((config.get("training") or {}) if isinstance(config.get("training"), dict) else {}).get("device"))
    if device is None:
        device = config.get("device") if isinstance(config.get("device"), str) else None

    has_final_metrics = bool(metrics_path.exists() and shot_1 and shot_5)
    if has_final_metrics:
        status = "completed"
    elif checkpoint_path.exists():
        status = "running"
    else:
        status = "unknown"

    updated_at = datetime.fromtimestamp(run_dir.stat().st_mtime, tz=timezone.utc).isoformat()
    return RunRecord(
        dataset=dataset,
        method=method,
        backbone=backbone,
        run_name=run_name,
        run_path=run_dir,
        status=status,
        device=device,
        num_episodes=int(num_episodes) if isinstance(num_episodes, (int, float)) else None,
        current_episode=int(current_episode) if isinstance(current_episode, (int, float)) else None,
        best_val_accuracy=float(best_val_accuracy) if isinstance(best_val_accuracy, (int, float)) else None,
        shot_1_mean=float(shot_1.get("mean_accuracy")) if isinstance(shot_1.get("mean_accuracy"), (int, float)) else None,
        shot_1_ci95=float(shot_1.get("ci95")) if isinstance(shot_1.get("ci95"), (int, float)) else None,
        shot_5_mean=float(shot_5.get("mean_accuracy")) if isinstance(shot_5.get("mean_accuracy"), (int, float)) else None,
        shot_5_ci95=float(shot_5.get("ci95")) if isinstance(shot_5.get("ci95"), (int, float)) else None,
        updated_at=updated_at,
    )


def scan_runs(results_root: Path) -> list[RunRecord]:
    if not results_root.exists():
        return []
    runs: list[RunRecord] = []
    for dataset_dir in sorted(p for p in results_root.iterdir() if p.is_dir()):
        for method_dir in sorted(p for p in dataset_dir.iterdir() if p.is_dir()):
            for backbone_dir in sorted(p for p in method_dir.iterdir() if p.is_dir()):
                for run_dir in sorted(p for p in backbone_dir.iterdir() if p.is_dir()):
                    record = parse_run(run_dir)
                    if record is not None:
                        runs.append(record)
    return runs


def choose_best_runs(records: list[RunRecord]) -> list[RunRecord]:
    best_by_key: dict[tuple[str, str, str], RunRecord] = {}
    for record in records:
        existing = best_by_key.get(record.key)
        if existing is None:
            best_by_key[record.key] = record
            continue
        if rank_record(record) > rank_record(existing):
            best_by_key[record.key] = record
    return sorted(best_by_key.values(), key=sort_key)


def rank_record(record: RunRecord) -> tuple[float, float, float, str]:
    completed_bonus = 1.0 if record.status == "completed" else 0.0
    val = record.best_val_accuracy if record.best_val_accuracy is not None else -1.0
    shot1 = record.shot_1_mean if record.shot_1_mean is not None else -1.0
    return (completed_bonus, val, shot1, record.run_name)


def sort_key(record: RunRecord) -> tuple[int, str, str, str]:
    try:
        dataset_index = DEFAULT_DATASET_ORDER.index(record.dataset)
    except ValueError:
        dataset_index = len(DEFAULT_DATASET_ORDER)
    return (dataset_index, record.dataset, record.method, record.backbone)


def format_metric(mean: float | None, ci95: float | None) -> str:
    if mean is None:
        return "N/A"
    if ci95 is None:
        return f"{mean:.2f}"
    return f"{mean:.2f} ± {ci95:.2f}"


def format_progress(record: RunRecord) -> str:
    if record.current_episode is None:
        return "N/A"
    if record.num_episodes is None:
        return str(record.current_episode)
    return f"{record.current_episode}/{record.num_episodes}"


def file_url(path: Path) -> str:
    return f"file://{quote(str(path))}"


def render_best_table(records: list[RunRecord]) -> str:
    if not records:
        return "<p class='empty'>No runs found.</p>"

    sections: list[str] = []
    grouped: dict[str, list[RunRecord]] = {}
    for record in records:
        grouped.setdefault(record.dataset, []).append(record)

    for dataset in sorted(grouped, key=lambda name: DEFAULT_DATASET_ORDER.index(name) if name in DEFAULT_DATASET_ORDER else len(DEFAULT_DATASET_ORDER)):
        rows = []
        for record in sorted(grouped[dataset], key=lambda item: (item.method, item.backbone)):
            best_val = "N/A" if record.best_val_accuracy is None else f"{record.best_val_accuracy:.2f}"
            rows.append(
                "<tr>"
                f"<td data-label='Method'>{html.escape(record.method)}</td>"
                f"<td data-label='Backbone'>{html.escape(record.backbone)}</td>"
                f"<td data-label='Best Val'>{html.escape(best_val)}</td>"
                f"<td data-label='5-way 1-shot'>{html.escape(format_metric(record.shot_1_mean, record.shot_1_ci95))}</td>"
                f"<td data-label='5-way 5-shot'>{html.escape(format_metric(record.shot_5_mean, record.shot_5_ci95))}</td>"
                f"<td data-label='Run'>{html.escape(record.run_name)}</td>"
                f"<td data-label='Path'><a href='{html.escape(file_url(record.run_path))}'>open</a></td>"
                "</tr>"
            )
        sections.append(
            f"""
            <section class="dataset-block">
              <h2>{html.escape(dataset)}</h2>
              <table>
                <thead>
                  <tr>
                    <th>Method</th>
                    <th>Backbone</th>
                    <th>Best Val</th>
                    <th>5-way 1-shot</th>
                    <th>5-way 5-shot</th>
                    <th>Run</th>
                    <th>Path</th>
                  </tr>
                </thead>
                <tbody>
                  {''.join(rows)}
                </tbody>
              </table>
            </section>
            """
        )
    return "\n".join(sections)


def render_html(records: list[RunRecord], results_root: Path, refresh_seconds: int) -> str:
    best_records = choose_best_runs(records)
    completed_count = sum(1 for record in records if record.status == "completed")
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta http-equiv="refresh" content="{refresh_seconds}">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Few-Shot Results Dashboard</title>
  <style>
    :root {{
      --bg: #f4f1ea;
      --panel: #fffdf8;
      --ink: #1c1a17;
      --muted: #6c6459;
      --line: #d9d1c6;
      --accent: #af3b2e;
      --accent-soft: #ead2cd;
      --good: #2b7a4b;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      padding: 24px;
      background: linear-gradient(180deg, #efe8dc 0%, var(--bg) 100%);
      color: var(--ink);
      font-family: Georgia, "Times New Roman", serif;
    }}
    h1, h2 {{ margin: 0 0 12px; }}
    p {{ margin: 0; }}
    a {{ color: var(--accent); text-decoration: none; }}
    a:hover {{ text-decoration: underline; }}
    .page {{
      max-width: 1400px;
      margin: 0 auto;
      display: grid;
      gap: 20px;
    }}
    .hero, .panel {{
      background: rgba(255, 253, 248, 0.94);
      border: 1px solid var(--line);
      border-radius: 18px;
      padding: 20px 22px;
      box-shadow: 0 10px 30px rgba(47, 35, 23, 0.06);
    }}
    .hero {{
      background:
        radial-gradient(circle at top right, rgba(175, 59, 46, 0.1), transparent 35%),
        linear-gradient(135deg, rgba(255, 255, 255, 0.98), rgba(250, 244, 236, 0.96));
    }}
    .hero-top {{
      display: flex;
      justify-content: space-between;
      gap: 16px;
      align-items: end;
      flex-wrap: wrap;
    }}
    .meta {{
      color: var(--muted);
      font-size: 0.96rem;
    }}
    .stats {{
      display: grid;
      gap: 12px;
      grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
      margin-top: 18px;
    }}
    .stat {{
      border: 1px solid var(--line);
      border-radius: 14px;
      padding: 14px 16px;
      background: var(--panel);
    }}
    .stat .label {{
      color: var(--muted);
      font-size: 0.9rem;
      text-transform: uppercase;
      letter-spacing: 0.06em;
    }}
    .stat .value {{
      font-size: 1.9rem;
      margin-top: 6px;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 0.96rem;
    }}
    th, td {{
      padding: 11px 10px;
      border-bottom: 1px solid var(--line);
      text-align: left;
      vertical-align: top;
    }}
    th {{
      font-size: 0.84rem;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--muted);
    }}
    tbody tr:hover {{
      background: rgba(175, 59, 46, 0.04);
    }}
    .dataset-block + .dataset-block {{
      margin-top: 18px;
    }}
    .empty {{
      color: var(--muted);
      padding: 8px 0 2px;
    }}
    .progress-wrap {{
      min-width: 220px;
    }}
    .progress-bar {{
      margin: 6px 0;
      width: 100%;
      height: 8px;
      background: #ebe3d8;
      border-radius: 999px;
      overflow: hidden;
    }}
    .progress-fill {{
      height: 100%;
      background: linear-gradient(90deg, var(--accent), #d77753);
    }}
    .footer {{
      color: var(--muted);
      font-size: 0.9rem;
    }}
    code {{
      font-family: "SFMono-Regular", Consolas, "Liberation Mono", monospace;
      background: #f1e8dd;
      border-radius: 6px;
      padding: 2px 6px;
    }}
    @media (max-width: 860px) {{
      body {{ padding: 14px; }}
      .hero, .panel {{ padding: 16px; border-radius: 14px; }}
      table, thead, tbody, th, td, tr {{ display: block; }}
      thead {{ display: none; }}
      tr {{
        border: 1px solid var(--line);
        border-radius: 12px;
        margin-bottom: 12px;
        padding: 8px 10px;
      }}
      td {{
        border: none;
        padding: 6px 0;
      }}
      td::before {{
        content: attr(data-label);
        display: block;
        font-size: 0.78rem;
        color: var(--muted);
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 3px;
      }}
    }}
  </style>
</head>
<body>
  <div class="page">
    <section class="hero">
      <div class="hero-top">
        <div>
          <h1>Few-Shot Results Dashboard</h1>
        </div>
      </div>
      <div class="stats">
        <div class="stat"><div class="label">Datasets</div><div class="value">{len({record.dataset for record in records})}</div></div>
        <div class="stat"><div class="label">Methods</div><div class="value">{len({record.method for record in records})}</div></div>
        <div class="stat"><div class="label">Backbones</div><div class="value">{len({record.backbone for record in records})}</div></div>
        <div class="stat"><div class="label">Completed Runs</div><div class="value">{completed_count}</div></div>
      </div>
    </section>

    <section class="panel">
      <h2>Best Completed Results</h2>
      <p class="meta">One best run per dataset, method, and backbone. Ranking prefers completed runs with higher validation accuracy.</p>
      {render_best_table(best_records)}
    </section>

  </div>
</body>
</html>
"""


def runs_to_json(records: list[RunRecord]) -> list[dict[str, Any]]:
    payload = []
    for record in sorted(records, key=sort_key):
        payload.append(
            {
                "dataset": record.dataset,
                "method": record.method,
                "backbone": record.backbone,
                "run_name": record.run_name,
                "run_path": str(record.run_path),
                "status": record.status,
                "device": record.device,
                "num_episodes": record.num_episodes,
                "current_episode": record.current_episode,
                "best_val_accuracy": record.best_val_accuracy,
                "test_5way_1shot_mean_accuracy": record.shot_1_mean,
                "test_5way_1shot_ci95": record.shot_1_ci95,
                "test_5way_5shot_mean_accuracy": record.shot_5_mean,
                "test_5way_5shot_ci95": record.shot_5_ci95,
                "updated_at": record.updated_at,
            }
        )
    return payload


class DashboardHandler(BaseHTTPRequestHandler):
    results_root: Path
    refresh_seconds: int

    def do_GET(self) -> None:  # noqa: N802
        records = scan_runs(self.results_root)
        if self.path == "/api/runs.json":
            self._send_json({"runs": runs_to_json(records)})
            return
        if self.path == "/api/best.json":
            self._send_json({"runs": runs_to_json(choose_best_runs(records))})
            return
        if self.path not in ("/", "/index.html"):
            self.send_error(404, "Not found")
            return
        body = render_html(records, self.results_root, self.refresh_seconds).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:
        sys.stderr.write("[dashboard] " + format % args + "\n")

    def _send_json(self, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, indent=2).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def parse_args() -> argparse.Namespace:
    workspace_root = find_workspace_root()
    parser = argparse.ArgumentParser(description="Live results dashboard for few-shot experiments.")
    parser.add_argument("--host", default="0.0.0.0", help="Bind host.")
    parser.add_argument("--port", type=int, default=8080, help="Bind port.")
    parser.add_argument(
        "--results-root",
        type=Path,
        default=workspace_root / "new_system" / "results",
        help="Root directory to scan for results.",
    )
    parser.add_argument("--refresh-seconds", type=int, default=10, help="HTML auto-refresh interval.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    handler_class = type(
        "ConfiguredDashboardHandler",
        (DashboardHandler,),
        {"results_root": args.results_root, "refresh_seconds": args.refresh_seconds},
    )
    server = ThreadingHTTPServer((args.host, args.port), handler_class)
    print(f"Serving dashboard on http://{args.host}:{args.port}")
    print(f"Scanning results under {args.results_root}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
