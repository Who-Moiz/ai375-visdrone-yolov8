"""
Generate a portable configs/VisDrone.yaml with the exact absolute dataset path
on whichever computer runs this script.

Does not alter original annotations or labels.
"""

import argparse
from pathlib import Path


VISDRONE_CLASSES = {
    0: "pedestrian",
    1: "people",
    2: "bicycle",
    3: "car",
    4: "van",
    5: "truck",
    6: "tricycle",
    7: "awning-tricycle",
    8: "bus",
    9: "motor",
}


def generate_yaml(dataset_root: Path, output_yaml: Path) -> Path:
    resolved_root = dataset_root.resolve()
    for sub in ("train/images", "val/images", "test-dev/images"):
        p = resolved_root / sub
        if not p.is_dir():
            raise FileNotFoundError(f"Expected dataset directory not found: {p}")

    names_block = "\n".join(f"  {k}: {v}" for k, v in VISDRONE_CLASSES.items())
    content = (
        "# Auto-generated portable VisDrone2019-DET configuration\n"
        "# NOTE: test-dev is strictly for final evaluation and must NEVER be used for training.\n\n"
        f"path: {resolved_root.as_posix()}\n"
        "train: train/images\n"
        "val: val/images\n"
        "test: test-dev/images\n\n"
        "names:\n"
        f"{names_block}\n"
    )
    output_yaml.parent.mkdir(parents=True, exist_ok=True)
    output_yaml.write_text(content, encoding="utf-8")
    return output_yaml


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Generate portable configs/VisDrone.yaml for current machine.")
    parser.add_argument("--dataset-root", type=Path, default=project_root / "datasets" / "VisDrone")
    parser.add_argument("--output", type=Path, default=project_root / "configs" / "VisDrone.yaml")
    args = parser.parse_args()

    out = generate_yaml(args.dataset_root, args.output)
    print(f"[PASS] Generated portable YAML: {out}")
    print(f"       Dataset root: {args.dataset_root.resolve().as_posix()}")


if __name__ == "__main__":
    main()
