"""Publish aggregate evidence and build a clean source-only GitHub ZIP locally."""
from __future__ import annotations
import argparse
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--zip-path", type=Path, default=ROOT.parent / "team_project_github.zip")
    args = parser.parse_args()
    results = ROOT / "doc" / "results"
    results.mkdir(parents=True, exist_ok=True)
    names = ["pipeline_summary.json", "timings.csv", "run.log", "audit_summary.json"]
    for prefix in ("validation", "time_validation"):
        names.extend(prefix + suffix for suffix in
                     ("_rmse.csv", "_ablation.csv", "_blend_weights.csv", "_error_by_group.csv", "_error_by_day.csv"))
    for name in names:
        path = args.output_dir / name
        if not path.is_file():
            raise FileNotFoundError("Run the full pipeline before packaging: " + str(path))
        shutil.copy2(str(path), str(results / name))
    included = []
    for folder in ("src", "scripts", "tests", "doc"):
        for path in (ROOT / folder).rglob("*"):
            if path.is_file() and "__pycache__" not in path.parts and path.suffix in (".py", ".md", ".csv", ".json", ".log", ".png", ".svg"):
                included.append(path)
    included.extend(ROOT / name for name in ("README.md", "A_HANDOFF.md", "requirements.txt", "requirements-tested.txt",
                                             "requirements-report.txt", ".gitignore", ".gitattributes", "data/README.md", "outputs/.gitkeep"))
    with zipfile.ZipFile(str(args.zip_path), "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted(included):
            bundle.write(str(path), "team_project/" + path.relative_to(ROOT).as_posix())
    with zipfile.ZipFile(str(args.zip_path)) as bundle:
        if bundle.testzip() is not None:
            raise RuntimeError("ZIP integrity check failed")
        forbidden = ("train.csv", "test.csv", "users.csv", "items.csv", "sample_submission.csv", "submission.csv")
        if any(Path(n).name in forbidden or "__pycache__" in n for n in bundle.namelist()):
            raise RuntimeError("Unexpected data or cache in publication ZIP")
    print("Prepared", len(included), "files:", args.zip_path)


if __name__ == "__main__":
    main()
