"""Smoke EDA entrypoint; full EDA is executed through the notebook."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from evaluation.eda import analyze


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/m5"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--smoke-series", type=int, default=4)
    args = parser.parse_args()
    summary, *_ = analyze(args.data_dir, args.output_dir, limit=args.smoke_series)
    plt.close("all")
    print(summary)


if __name__ == "__main__":
    main()
