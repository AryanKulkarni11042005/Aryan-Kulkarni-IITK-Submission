import json

from vaidh.core.access import SHARED, visible_versions
from vaidh.core.registry import Registry, file_sha256
from vaidh.ingest.pdf_text import ROOT

REQUIRED_INPUTS = ROOT / "data" / "required_inputs.json"


def check_duplicate(registry: Registry) -> None:
    duplicate_check = json.loads(REQUIRED_INPUTS.read_text(encoding="utf-8"))["duplicate_check"]
    original, alias = duplicate_check["original"], duplicate_check["alias"]
    decision, version = registry.register_upload(alias, owner=SHARED)
    alias_paths = [a.path for a in version.aliases]
    print("Hindi duplicate check")
    print(f"  original: {original}  sha256 {file_sha256(original)}")
    print(f"  alias:    {alias}  sha256 {file_sha256(alias)}")
    print(f"  decision: {decision} -> {version.document_id} {version.version_id}, aliases {alias_paths}")


def check_revision(registry: Registry) -> None:
    citation = registry.cite_sentence("matter-a-response", "v1", 1, "paid")

    print("\nmatter-a reply citation")
    print(f"  with v1 active: {registry.resolve(citation, 'matter-a')}")
    registry.set_active("matter-a-response", "v2")
    print(f"  with v2 active: {registry.resolve(citation, 'matter-a')}")
    try:
        registry.resolve(citation, "matter-b")
    except PermissionError as error:
        print(f"  matter-b resolving it: PermissionError({error})")


def print_visibility(registry: Registry) -> None:
    print("\nvisible documents")
    for matter_id in ("matter-a", "matter-b"):
        ids = sorted({v.document_id for v in visible_versions(registry, matter_id)})
        print(f"  {matter_id}: {ids}")


def main() -> None:
    registry = Registry.load()
    check_duplicate(registry)
    check_revision(registry)
    print_visibility(registry)


if __name__ == "__main__":
    main()
