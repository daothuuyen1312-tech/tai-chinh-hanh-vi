from __future__ import annotations

import argparse
import os
import subprocess
import sys

STEPS = [
    ["src.collectors.merge_articles"],
    ["src.preprocess.prepare_articles"],
    ["src.sentiment.auto_label"],
    ["src.sentiment.predict"],
    ["src.prices.fetch_prices"],
    ["src.analysis.research_outputs"],
    ["src.analysis.make_charts"],
    ["src.report.build_report"],
]


def run_module(args: list[str]) -> None:
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    subprocess.run([sys.executable, "-m", *args], check=True, env=env)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the HSG data and analysis pipeline.")
    parser.add_argument("--skip-prices", action="store_true")
    parser.add_argument("--skip-report", action="store_true")
    args = parser.parse_args()
    for step in STEPS:
        if args.skip_prices and step[0] == "src.prices.fetch_prices":
            continue
        if args.skip_report and step[0] == "src.report.build_report":
            continue
        run_module(step)


if __name__ == "__main__":
    main()
