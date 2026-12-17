"""A-part: verify the PaddlePaddle environment and the mounted dataset."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

from .prepare_data import find_data_root


def collect(data_root: str | Path | None = None, artifacts_dir: str | Path = "artifacts") -> dict:
    report: dict = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "working_directory": str(Path.cwd()),
        "numpy": None,
        "paddle": {"available": False},
        "dataset": {"available": False},
        "artifacts": {"available": False},
    }
    try:
        import numpy as np

        report["numpy"] = np.__version__
    except ImportError as exc:
        report["numpy"] = f"unavailable: {exc}"

    try:
        import paddle

        info = {
            "available": True,
            "version": paddle.__version__,
            "compiled_with_cuda": bool(paddle.is_compiled_with_cuda()),
        }
        try:
            info["device_count"] = int(paddle.device.cuda.device_count())
        except Exception:  # different Paddle versions expose this differently
            info["device_count"] = "unknown"
        try:
            info["current_device"] = str(paddle.get_device())
        except Exception:
            info["current_device"] = "unknown"
        report["paddle"] = info
    except Exception as exc:
        report["paddle"] = {"available": False, "error": repr(exc)}

    try:
        source = find_data_root(data_root)
        report["dataset"] = {
            "available": True,
            "path": source.as_posix(),
            "is_archive": source.is_file(),
            "size_bytes": source.stat().st_size if source.is_file() else None,
        }
    except Exception as exc:
        report["dataset"] = {"available": False, "error": repr(exc)}

    stats_path = Path(artifacts_dir) / "split_stats.json"
    if stats_path.exists():
        report["artifacts"] = {
            "available": True,
            "split_stats": stats_path.as_posix(),
            "splits": json.loads(stats_path.read_text(encoding="utf-8"))["splits"],
        }
    else:
        report["artifacts"] = {
            "available": False,
            "hint": "run: python -m a_data.prepare_data",
        }

    out = Path(artifacts_dir) / "environment_check.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    report["report_path"] = out.as_posix()
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--artifacts-dir", default="artifacts")
    args = parser.parse_args()
    print(json.dumps(collect(args.data_root, args.artifacts_dir), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
