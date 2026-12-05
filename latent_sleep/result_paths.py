from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def record_result_path(path: Path, root: Path = PROJECT_ROOT) -> str:
    return path.resolve().relative_to(root.resolve()).as_posix()


def resolve_result_path(value: str, root: Path = PROJECT_ROOT) -> Path:
    """Resolve current relative paths and legacy absolute paths after relocation."""
    path = Path(value)
    if path.is_absolute():
        results_components = [index for index, part in enumerate(path.parts) if part == "results"]
        if not results_components:
            return path
        path = Path(*path.parts[results_components[-1]:])
    return root / path
