"""Rebuild the published controller split and check the internal test inputs."""

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from _layout import ROOT, read, sha
from fetch_validation import clip_info


def check_digest(path, expected):
    if not path.is_file():
        raise SystemExit(f"Missing input: {path.relative_to(ROOT)}")
    if sha(path) != expected:
        raise SystemExit(f"SHA-256 mismatch: {path.relative_to(ROOT)}")


def main():
    manifest = read(ROOT / "configs/frozen/controller_v1/splits.json")
    partitions = manifest["partitions"]
    development = ROOT / "data/raw/dcase2019_validation_youtube"
    public_annotations = ROOT / "cache/DCASE2019_task4/dataset/metadata/eval/public.tsv"
    check_digest(public_annotations, manifest["public_metadata_sha256"])
    with public_annotations.open(newline="") as stream:
        public_ids = {
            Path(row["filename"]).stem.rsplit("_", 2)[0]
            for row in csv.DictReader(stream, delimiter="\t")
        }

    # Use the original recovered inventory, including the recorded exclusion.
    inventory = [
        record["filename"] for partition in partitions.values() for record in partition
    ] + [record["filename"] for record in manifest["excluded_public_overlap"]]
    groups = defaultdict(list)
    excluded = []
    for filename in inventory:
        source_id, _, _ = clip_info(filename)
        if source_id in public_ids:
            excluded.append(filename)
        else:
            groups[source_id].append(filename)

    if sorted(excluded) != sorted(r["filename"] for r in manifest["excluded_public_overlap"]):
        raise SystemExit("The public-source exclusion differs from the published split.")
    source_ids = np.random.default_rng(manifest["seed"]).permutation(sorted(groups))
    train_end = int(0.70 * len(source_ids))
    validation_end = train_end + int(0.15 * len(source_ids))
    assignments = {
        "train": source_ids[:train_end],
        "validation": source_ids[train_end:validation_end],
        "test": source_ids[validation_end:],
    }
    for name, ids in assignments.items():
        assigned = sorted(filename for source_id in ids for filename in groups[source_id])
        expected = [r["filename"] for r in partitions[name]]
        if assigned != expected:
            raise SystemExit(f"The regenerated {name} partition differs from the manifest.")
        print(f"{name}: {len(assigned)} recordings match", flush=True)

    check_digest(development / "validation.tsv", manifest["annotation_sha256"])
    for record in partitions["test"]:
        check_digest(development / "wav" / record["filename"], record["sha256"])
    print("PASS: internal test WAVs and labels match the published SHA-256 hashes.")


if __name__ == "__main__":
    main()
