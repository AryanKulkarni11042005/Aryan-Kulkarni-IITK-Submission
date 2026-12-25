import sys
import zipfile
from pathlib import Path

from vaidh.ingest.pdf_text import ROOT

DEFAULT_NAME = "vaidh_submission.zip"
EXCLUDED_FOLDERS = {".venv", ".git", "__pycache__", ".ruff_cache", ".github"}
EXCLUDED_NAMES = {".DS_Store"}
EXCLUDED_SUFFIXES = {".pyc", ".zip"}
REQUIRED_FOLDERS = ("artifacts", "logs", "predictions", "reports")


def included(path: Path) -> bool:
    relative = path.relative_to(ROOT)
    return (
        path.is_file()
        and not EXCLUDED_FOLDERS & set(relative.parts[:-1])
        and path.name not in EXCLUDED_NAMES
        and path.suffix not in EXCLUDED_SUFFIXES
    )


def main() -> None:
    target = ROOT / (sys.argv[1] if len(sys.argv) > 1 else DEFAULT_NAME)
    target.unlink(missing_ok=True)
    files = sorted(p for p in ROOT.rglob("*") if included(p))
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            # as_posix keeps forward slashes inside the zip on Windows too.
            archive.write(path, path.relative_to(ROOT).as_posix())
    top_folders = {p.relative_to(ROOT).parts[0] for p in files}
    missing = [folder for folder in REQUIRED_FOLDERS if folder not in top_folders]
    if missing:
        target.unlink()
        sys.exit(f"missing {', '.join(missing)} in the zip")
    print(f"wrote {target.name}: {len(files)} files, {target.stat().st_size / 2**20:.0f} MiB")


if __name__ == "__main__":
    main()
