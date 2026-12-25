from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vaidh.core.registry import DocumentVersion, Registry

SHARED = "shared"


def visible_owners(matter_id: str) -> set[str]:
    return {SHARED, matter_id}


def can_see(owner: str, matter_id: str) -> bool:
    return owner in visible_owners(matter_id)


def visible_versions(registry: Registry, matter_id: str) -> list[DocumentVersion]:
    # Copies, so a caller can't see or edit another client's alias paths on the stored version.
    return [
        replace(version, aliases=[a for a in version.aliases if can_see(a.owner, matter_id)])
        for version in registry.all_versions()
        if can_see(version.owner, matter_id)
    ]


MATTER_ARTIFACTS = Path(__file__).resolve().parents[2] / "artifacts" / "matters"
NOT_AVAILABLE = "not available for this client"


def matter_artifact_path(owner: str, name: str) -> Path:
    path = (MATTER_ARTIFACTS / owner / name).resolve()
    # Names come from callers; refuse anything that climbs out of the owner's folder.
    if MATTER_ARTIFACTS / owner not in path.parents:
        raise ValueError(f"{name!r} is outside the {owner} folder")
    return path


def read_matter_artifact(matter_id: str, owner: str, name: str) -> str | None:
    if not can_see(owner, matter_id):
        return None
    path = matter_artifact_path(owner, name)
    return path.read_text(encoding="utf-8") if path.exists() else None


def write_matter_artifact(owner: str, name: str, content: str) -> Path:
    path = matter_artifact_path(owner, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def read_owned_file(matter_id: str, owner: str, path: Path) -> str | None:
    # Reports and predictions outside the matter folders are public outputs, owned by SHARED.
    if not can_see(owner, matter_id) or not path.exists():
        return None
    return path.read_text(encoding="utf-8")
