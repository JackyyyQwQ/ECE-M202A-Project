"""Run the four headline controller policies on the official public recordings."""

import argparse
import json
import os
from pathlib import Path
import sys

from _layout import ROOT, prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "results/runtime/matplotlib"))
    runtime_dir = prepare()
    os.chdir(runtime_dir)
    sys.path[:0] = [str(runtime_dir), str(runtime_dir / "receiver")]

    from frozen_v13_evaluation.core import Runtime, legacy, replay_one
    from frozen_v13_evaluation.run import frozen, verify_public
    from public_controller_evaluation import DATA

    records, labels = verify_public()
    specs = {spec["id"]: spec for spec in frozen()["policies"]}
    runtime = Runtime(records, Path("output/public_headline/cache"), raw=DATA, labels=labels)
    configs = (
        ("REPORT", False),
        ("V1-2000", False),
        ("V1.3-R1-2026", True),
        ("V1.3-R1-2026", False),
    )
    results = [[] for _ in configs]
    for index, record in enumerate(records, start=1):
        for (policy, refine), clips in zip(configs, results):
            row, _ = replay_one(runtime, record, specs[policy], allow_refine=refine)
            clips.append(row)
        if index % 25 == 0 or index == len(records):
            print(f"{index}/{len(records)} public recordings complete", flush=True)
    report = {
        "recordings": len(records),
        "source_groups": len({record["source_id"] for record in records}),
        "results": [
            {"policy": policy, "refine_enabled": refine, "metrics": legacy.summarize(clips)}
            for (policy, refine), clips in zip(configs, results)
        ],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
