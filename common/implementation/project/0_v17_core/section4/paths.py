"""Output confinement shared by A/B. Batch 20260919-155242."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_ROOT = Path("C:/Users/zhf/Desktop/ZHNAGYU/data_采集数据/data/data")


def within(path, root):
    try:
        Path(path).relative_to(Path(root))
        return True
    except ValueError:
        return False


def project_path(path):
    p = Path(path)
    return (p if p.is_absolute() else PROJECT_ROOT / p).resolve()


def resolve_output_dir(project_root, raw_root, output_dir):
    """Resolve existing Windows junctions before creating any output.

    Also protect the actual campaign even if a caller supplies a fixture root.
    Does not create a directory or alter any input permissions.
    """
    project = Path(project_root).resolve()
    lexical_base = project / "outputs" / "section4"
    base = lexical_base.resolve()
    if not within(base, project) or base == project:
        raise ValueError("outputs/section4 escapes project through a link")
    p = Path(output_dir)
    target = (p if p.is_absolute() else project / p).resolve()
    for protected in (Path(raw_root).resolve(), RAW_ROOT.resolve()):
        if within(target, protected):
            raise ValueError("output must never be inside original data")
    if not within(target, base) or target == base:
        raise ValueError("output must be a run subdirectory of project outputs/section4")
    return target
