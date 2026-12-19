"""
Safely extract VisDrone2019-DET ZIP archives from Downloads into datasets/VisDrone/{train,val,test-dev}.

- Prevents ZIP path traversal
- Normalizes nested top-level directories (e.g., VisDrone2019-DET-train/ -> train/)
- Skips .DS_Store and __MACOSX metadata
- Refuses to overwrite existing split directories
- Preserves original ZIP files
"""

import shutil
import zipfile
from pathlib import Path


ARCHIVES = {
    "train": (Path(r"C:\Users\amoiz\Downloads\VisDrone2019-DET-train.zip"), "VisDrone2019-DET-train/"),
    "val": (Path(r"C:\Users\amoiz\Downloads\VisDrone2019-DET-val.zip"), "VisDrone2019-DET-val/"),
    "test-dev": (Path(r"C:\Users\amoiz\Downloads\VisDrone2019-DET-test-dev.zip"), ""),
}


def safe_extract_split(zip_path: Path, strip_prefix: str, target_split_dir: Path) -> int:
    if not zip_path.is_file():
        raise FileNotFoundError(f"ZIP archive not found: {zip_path}")
    if target_split_dir.exists():
        raise FileExistsError(f"Target split directory already exists (refusing to overwrite): {target_split_dir}")

    target_split_dir.mkdir(parents=True, exist_ok=False)
    target_root_resolved = target_split_dir.resolve()
    extracted_count = 0

    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            raw_name = info.filename.replace("\\", "/")
            if "__MACOSX/" in raw_name or raw_name.endswith(".DS_Store"):
                continue
            if raw_name.startswith("/") or ".." in Path(raw_name).parts or ":" in raw_name:
                raise ValueError(f"Suspicious ZIP path detected: {info.filename}")

            rel_name = raw_name[len(strip_prefix):] if strip_prefix and raw_name.startswith(strip_prefix) else raw_name
            if not rel_name:
                continue

            dest_path = (target_split_dir / rel_name).resolve()
            if target_root_resolved not in dest_path.parents:
                raise ValueError(f"Path traversal blocked: {info.filename} -> {dest_path}")

            dest_path.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, open(dest_path, "wb") as dst:
                shutil.copyfileobj(src, dst)
            extracted_count += 1

    return extracted_count


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    visdrone_root = project_root / "datasets" / "VisDrone"
    visdrone_root.mkdir(parents=True, exist_ok=True)

    for split, (zip_path, prefix) in ARCHIVES.items():
        target_dir = visdrone_root / split
        print(f"Extracting {zip_path.name} -> {target_dir} ...")
        count = safe_extract_split(zip_path, prefix, target_dir)
        print(f"  Extracted {count} files.")


if __name__ == "__main__":
    main()
