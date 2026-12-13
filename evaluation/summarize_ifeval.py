"""Extract the four IFEval accuracies and their unweighted mean."""
import argparse
import json
from pathlib import Path

METRICS = ["inst_level_strict_acc", "prompt_level_strict_acc",
           "inst_level_loose_acc", "prompt_level_loose_acc"]


def summarize(data):
    results = data["results"]["ifeval"]
    values = {}
    for metric in METRICS:
        matches = [value for key, value in results.items()
                   if key.split(",")[0] == metric]
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one result for {metric}.")
        values[metric] = float(matches[0])
    values["ifeval_average"] = sum(values.values()) / 4
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(json.loads(args.results.read_text(encoding="utf-8"))), indent=2))


if __name__ == "__main__":
    main()
