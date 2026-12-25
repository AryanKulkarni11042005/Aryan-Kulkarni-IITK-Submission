import hashlib
import json
from collections.abc import Callable
from typing import Any

from vaidh.core.registry import DocumentVersion, Registry

Dependency = tuple[str, str, str]
CacheKey = tuple[str, str, tuple[Dependency, ...]]


def dependencies(versions: list[DocumentVersion]) -> tuple[Dependency, ...]:
    return tuple(sorted((v.document_id, v.version_id, v.sha256) for v in versions))


def fingerprint(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16]


class ResultCache:
    def __init__(self) -> None:
        self._store: dict[CacheKey, Any] = {}
        self.hits = 0
        self.misses = 0

    def get_or_compute(
        self, kind: str, matter_id: str, deps: tuple[Dependency, ...], compute: Callable[[], Any]
    ) -> Any:
        # The matter is part of the key, so one client's cached result is never served to another.
        key = (kind, matter_id, deps)
        if key in self._store:
            self.hits += 1
            return self._store[key]
        self.misses += 1
        self._store[key] = compute()
        return self._store[key]

    def invalidate_document(self, document_id: str) -> int:
        stale = [key for key in self._store if any(dep[0] == document_id for dep in key[2])]
        for key in stale:
            del self._store[key]
        return len(stale)

    def __len__(self) -> int:
        return len(self._store)


def switch_active_version(registry: Registry, cache: ResultCache, document_id: str, version_id: str) -> int:
    registry.set_active(document_id, version_id)
    return cache.invalidate_document(document_id)


def cached_comparison(cache: ResultCache, registry: Registry, matter_id: str) -> dict:
    from vaidh.review.compare import active_party_documents, compare_matter

    deps = dependencies(active_party_documents(registry, matter_id))
    return cache.get_or_compute("comparison", matter_id, deps, lambda: compare_matter(registry, matter_id))


def claim_dependencies(registry: Registry, cited: dict) -> tuple[Dependency, ...]:
    document_id = cited["document_id"]
    try:
        active = registry.active_version(document_id)
    except KeyError:
        # Corpus evidence has no versions; its content hash is the dependency.
        return ((document_id, "corpus", cited.get("text_sha256", "")),)
    cited_version = registry.get(document_id, cited.get("version_id", active))
    active_version = registry.get(document_id, active)
    return dependencies([cited_version, active_version])


def cached_claim(cache: ResultCache, registry: Registry, claim: str, cited: dict, matter_id: str) -> dict:
    from vaidh.review.claims import check_claim

    kind = f"claim:{fingerprint([claim, cited])}"
    deps = claim_dependencies(registry, cited)
    return cache.get_or_compute(kind, matter_id, deps, lambda: check_claim(claim, cited, matter_id, registry))
