"""Export two frozen v08 replay models; run verification afterward."""

import argparse
import json
from pathlib import Path

from weight_dynamics.modeling.pmdata_export import export_pmdata_artifacts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, default=Path("data/processed/pmdata/v01"))
    parser.add_argument("--input", type=Path, default=Path("data/processed/pmdata/activity_v06"))
    parser.add_argument(
        "--reference", type=Path, default=Path("reports/generated/pmdata/activity_ablation_v08")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("reports/generated/pmdata/artifact_export_v13")
    )
    args = parser.parse_args()
    result = export_pmdata_artifacts(args.original, args.input, args.reference, args.output)
    print(json.dumps(result, indent=2))
    print(f"Exported research bundle: {args.output.resolve()}")


if __name__ == "__main__":
    main()
