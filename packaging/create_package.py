"""Create a clean SnapSecure ZIP for another Windows PC."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


PROJECT_FOLDER = Path(__file__).resolve().parent.parent
PACKAGE_PATH = Path(__file__).resolve().parent / "SnapSecure_Portable.zip"

ROOT_FILES = ["app.py", "requirements.txt", "README.md", ".gitignore"]
EXTRA_FILES = [
    "scripts/install_windows.bat",
    "scripts/run_windows.bat",
    "packaging/create_package.py",
]
PROJECT_FOLDERS = ["modules", "templates", "static", "config", "temp"]

EXCLUDED_NAMES = {
    "__pycache__", ".git", ".venv", ".agent", ".agents", ".codex",
    "codex", "uploads", "downloads", "debug_outputs",
}
EXCLUDED_SUFFIXES = {".pyc", ".pyo", ".log"}


def should_include(file_path):
    relative_path = file_path.relative_to(PROJECT_FOLDER)
    if relative_path.as_posix() == "temp/.gitkeep":
        return True
    if any(part in EXCLUDED_NAMES for part in relative_path.parts):
        return False
    if file_path.suffix.lower() in EXCLUDED_SUFFIXES:
        return False
    return file_path.name != PACKAGE_PATH.name


def add_file(zip_file, file_path):
    archive_name = Path("SnapSecure") / file_path.relative_to(PROJECT_FOLDER)
    zip_file.write(file_path, archive_name.as_posix())


def create_package():
    if PACKAGE_PATH.exists():
        PACKAGE_PATH.unlink()

    with ZipFile(PACKAGE_PATH, "w", ZIP_DEFLATED) as zip_file:
        for relative_name in ROOT_FILES + EXTRA_FILES:
            file_path = PROJECT_FOLDER / relative_name
            if file_path.is_file():
                add_file(zip_file, file_path)

        for folder_name in PROJECT_FOLDERS:
            folder_path = PROJECT_FOLDER / folder_name
            if not folder_path.is_dir():
                continue
            for file_path in folder_path.rglob("*"):
                if file_path.is_file() and should_include(file_path):
                    add_file(zip_file, file_path)

    print(f"Package created: {PACKAGE_PATH}")
    print("Uploads, caches, debug files, and old screenshots were excluded.")


if __name__ == "__main__":
    create_package()
