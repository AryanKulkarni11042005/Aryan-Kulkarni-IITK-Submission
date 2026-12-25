import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from vaidh.core.access import SHARED, can_see
from vaidh.ingest.pdf_text import ROOT, extract_text

MANIFEST = ROOT / "data" / "document_manifest.json"
SENTENCE = re.compile(r"[^.]*\.")


@dataclass
class Alias:
    path: str
    owner: str


@dataclass
class DocumentVersion:
    document_id: str
    version_id: str
    path: str
    owner: str
    language: str
    sha256: str
    revision_of: str | None
    title: str
    aliases: list[Alias] = field(default_factory=list)


@dataclass
class Citation:
    document_id: str
    version_id: str
    page: int
    offset_start: int
    offset_end: int


def file_sha256(path: str) -> str:
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


class Registry:
    def __init__(self) -> None:
        self._versions: dict[tuple[str, str], DocumentVersion] = {}
        self._active: dict[str, str] = {}

    @classmethod
    def load(cls) -> "Registry":
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        registry = cls()
        for entry in manifest["public_raw_documents"]:
            registry._load_entry(entry, SHARED)
        for entry in manifest["private_matter_documents"]:
            registry._load_entry(entry, entry["matter_id"])
        return registry

    def _load_entry(self, entry: dict, owner: str) -> None:
        sha256 = file_sha256(entry["path"])
        if sha256 != entry["sha256"]:
            raise ValueError(f"sha256 mismatch for {entry['path']}")
        existing = self._find_by_sha256(sha256, owner)
        if existing:
            self._add_alias(existing, entry["path"], owner)
            return
        version = DocumentVersion(
            document_id=entry["document_id"],
            version_id=entry["version_id"],
            path=entry["path"],
            owner=owner,
            language=entry["language"],
            sha256=sha256,
            revision_of=entry.get("revision_of"),
            title=entry.get("title", entry["document_id"]),
        )
        self._versions[(version.document_id, version.version_id)] = version
        # Documents without active_at_start have a single version, which is active.
        if entry.get("active_at_start", True):
            self._active[version.document_id] = version.version_id

    def all_versions(self) -> list[DocumentVersion]:
        return list(self._versions.values())

    def active_version(self, document_id: str) -> str:
        return self._active[document_id]

    def get(self, document_id: str, version_id: str) -> DocumentVersion:
        return self._versions[(document_id, version_id)]

    def _find_by_sha256(self, sha256: str, owner: str) -> DocumentVersion | None:
        # Only match what the uploader may see, so a duplicate never reveals another client's file.
        return next(
            (v for v in self._versions.values() if v.sha256 == sha256 and can_see(v.owner, owner)),
            None,
        )

    def _add_alias(self, version: DocumentVersion, path: str, owner: str) -> None:
        alias = Alias(path, owner)
        if path != version.path and alias not in version.aliases:
            version.aliases.append(alias)

    def register_upload(
        self, path: str, owner: str, revision_of_document: str | None = None
    ) -> tuple[str, DocumentVersion]:
        sha256 = file_sha256(path)
        existing = self._find_by_sha256(sha256, owner)
        if existing:
            self._add_alias(existing, path, owner)
            return "duplicate", existing
        if revision_of_document:
            return "new_version", self._add_revision(path, owner, sha256, revision_of_document)
        return "new_document", self._add_document(path, owner, sha256)

    def _add_revision(self, path: str, owner: str, sha256: str, document_id: str) -> DocumentVersion:
        current = self.get(document_id, self.active_version(document_id))
        if current.owner != owner:
            raise PermissionError(f"{owner} cannot revise {document_id}")
        version_count = sum(1 for doc_id, _ in self._versions if doc_id == document_id)
        version = DocumentVersion(
            document_id=document_id,
            version_id=f"v{version_count + 1}",
            path=path,
            owner=owner,
            language=current.language,
            sha256=sha256,
            revision_of=current.version_id,
            title=current.title,
        )
        self._versions[(document_id, version.version_id)] = version
        return version

    def _add_document(self, path: str, owner: str, sha256: str) -> DocumentVersion:
        # Owner + content hash: stable across renames, and two clients' copies never share an id.
        version = DocumentVersion(
            document_id=f"upload-{owner}-{sha256[:12]}",
            version_id="v1",
            path=path,
            owner=owner,
            language="unknown",
            sha256=sha256,
            revision_of=None,
            title=Path(path).stem,
        )
        self._versions[(version.document_id, version.version_id)] = version
        self._active[version.document_id] = version.version_id
        return version

    def set_active(self, document_id: str, version_id: str) -> None:
        self.get(document_id, version_id)
        self._active[document_id] = version_id

    def cite_sentence(self, document_id: str, version_id: str, page: int, word: str) -> Citation:
        text = extract_text(self.get(document_id, version_id).path, page)
        for match in SENTENCE.finditer(text):
            sentence = match.group()
            if word in sentence:
                start = match.start() + len(sentence) - len(sentence.lstrip())
                return Citation(document_id, version_id, page, start, match.end())
        raise ValueError(f"no sentence containing {word!r} in {document_id} {version_id} p{page}")

    def resolve(self, citation: Citation, matter_id: str) -> dict:
        version = self.get(citation.document_id, citation.version_id)
        if not can_see(version.owner, matter_id):
            raise PermissionError(f"{citation.document_id} is not visible to {matter_id}")
        page_text = extract_text(version.path, citation.page)
        active = self.active_version(citation.document_id)
        return {
            "document_id": version.document_id,
            "version_id": version.version_id,
            "path": version.path,
            "page": citation.page,
            "text": page_text[citation.offset_start : citation.offset_end],
            "newer_version": active if active != version.version_id else None,
        }
