from __future__ import annotations

import argparse
import os
import subprocess
import sys

STEPS = [
    ["src.collectors.extract_f319_posts"],
    ["src.collectors.merge_articles"],
    ["src.preprocess.prepare_articles"],
    ["src.sentiment.auto_label"],
    ["src.sentiment.predict"],
    ["src.prices.fetch_prices"],
    ["src.analysis.research_outputs"],
    ["src.analysis.forecast_sentiment"],
    ["src.analysis.make_charts"],
]


def run_module(args: list[str]) -> None:
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    subprocess.run([sys.executable, "-m", *args], check=True, env=env)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the HSG data and analysis pipeline.")
    parser.add_argument(
        "--collect",
        action="store_true",
        help="Collect more HSG articles before running the offline pipeline.",
    )
    parser.add_argument("--target-articles", type=int, default=6000)
    parser.add_argument("--skip-prices", action="store_true")
    args = parser.parse_args()
    if args.collect:
        run_module(["src.collectors.collect_articles", "--target", str(args.target_articles)])
    for step in STEPS:
        if args.skip_prices and step[0] == "src.prices.fetch_prices":
            continue
        run_module(step)


if __name__ == "__main__":
    main()
