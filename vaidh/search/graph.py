import json
import logging
import re
from dataclasses import dataclass
from functools import lru_cache

import networkx as nx

from vaidh.core.access import SHARED, can_see
from vaidh.search.filters import apply_filters
from vaidh.search.hybrid import POOL, RRF_K, rank, to_result
from vaidh.search.passages import ARTIFACTS, load_passages
from vaidh.search.petition import sentence_spans

GRAPH = ARTIFACTS / "graph.json"
GRAPH_TOP_PASSAGES = 5

ACT_ALIASES = {
    "indian contract act": "contract_act",
    "contract act": "contract_act",
    "arbitration and conciliation act": "arbitration_conciliation_act",
    # Pre-1996 judgments that say "the Arbitration Act" mean the 1940 Act, a different statute.
    "arbitration act": "arbitration_act_1940",
    "limitation act": "limitation_act",
    "indian evidence act": "evidence_act",
    "evidence act": "evidence_act",
    "specific relief act": "specific_relief_act",
    "sale of goods act": "sale_of_goods_act",
}
# Capitalised words, allowing "of", "and", "the" inside a name ("Transfer of Property Act").
ACT_WORDS = r"(?:[A-Z][A-Za-z]+\s+(?:(?:of|and|the)\s+)*){1,7}Act\b(?:,?\s*\d{4})?"
GENERIC_ACT = re.compile(r"^(?:the|this|said|that|impugned|principal|present)\s+act$", re.I)
ACT_NAME = re.compile(rf"\b{ACT_WORDS}")
SECTION = re.compile(
    r"\b(?:[Ss]ections?|[Ss]s?\.|u/s\.?)\s*(?P<numbers>\d+[A-Z]?(?:\s*(?:,|and|&)\s*\d+[A-Z]?)*)"
    rf"(?:\s*\(\d+\))?(?P<tail>\s+(?:of|under)\s+(?P<act>(?:the\s+)?(?:{ACT_WORDS}|Act\b)))?"
)
STATUTE_HEADING = re.compile(r"(?m)^\s*(?P<number>\d+[A-Z]?)\.\s*(?P<title>[A-Z][\s\S]{0,200}?)\.\s*—")

log = logging.getLogger("graph")


@dataclass
class Mention:
    section: str
    start: int
    end: int


def act_key(name: str) -> str | None:
    if GENERIC_ACT.match(name.strip()):
        return None
    words = re.sub(r",?\s*\d{4}$", "", name).strip()
    words = re.sub(r"^(?:(?:the|in|under|by|of|and|see|section|sections)\s+)+", "", words, flags=re.I).lower()
    if "arbitration act" in words and "1996" in name:
        return "arbitration_conciliation_act"
    return ACT_ALIASES.get(words, re.sub(r"\W+", "_", words).strip("_"))


def acts_named(text: str) -> set[str]:
    return {key for m in ACT_NAME.finditer(text) if (key := act_key(m.group(0)))}


def section_mentions(text: str, source: str) -> list[Mention]:
    named = acts_named(text)
    mentions = []
    for match in SECTION.finditer(text):
        act = act_key(match.group("act")) if match.group("act") else None
        if act is None:
            # "the Act" or a bare section number is linked only when exactly one Act is named nearby.
            if len(named) != 1:
                log.info(f"ambiguous: {source} '{match.group(0)[:60]}' with acts named {sorted(named)}; skipped")
                continue
            act = next(iter(named))
        for number in re.findall(r"\d+[A-Z]?", match.group("numbers")):
            mentions.append(Mention(f"{act}:s{number}", match.start(), match.end()))
    return mentions


def sentence_at(text: str, position: int) -> tuple[int, int]:
    return next(((s, e) for s, e in sentence_spans(text) if s <= position < e), (position, position))


def statute_sections(document: dict, passages: list[dict]) -> list[tuple[str, dict, tuple[int, int]]]:
    act = act_key(document["title"].split(" - ")[0])
    found = []
    for heading in STATUTE_HEADING.finditer(document["text"]):
        span = (heading.start("number"), heading.end())
        # A heading can straddle a passage boundary; it belongs to the passage holding most of it.
        holder = max(passages, key=lambda p: min(p["offset_end"], span[1]) - max(p["offset_start"], span[0]))
        found.append((f"{act}:s{heading.group('number')}", holder, span))
    return found


def add_judgment(graph: nx.DiGraph, document: dict, passages: list[dict]) -> None:
    graph.add_node(f"doc:{document['document_id']}", kind="judgment", title=document["title"])
    for passage in passages:
        for mention in section_mentions(passage["text"], passage["passage_id"]):
            start, end = sentence_at(passage["text"], mention.start)
            support = {
                "passage_id": passage["passage_id"],
                "offset_start": passage["offset_start"] + start,
                "offset_end": passage["offset_start"] + end,
                "sentence": " ".join(passage["text"][start:end].split()),
            }
            graph.add_node(f"section:{mention.section}", kind="section")
            edge = graph.get_edge_data(f"doc:{document['document_id']}", f"section:{mention.section}")
            if edge is None:
                graph.add_edge(
                    f"doc:{document['document_id']}",
                    f"section:{mention.section}",
                    relation="mentions",
                    supports=[support],
                )
            elif support not in edge["supports"]:
                edge["supports"].append(support)


def add_statute(graph: nx.DiGraph, document: dict, passages: list[dict]) -> None:
    graph.add_node(f"doc:{document['document_id']}", kind="statute", title=document["title"])
    for section, passage, (start, end) in statute_sections(document, passages):
        graph.add_node(f"section:{section}", kind="section")
        graph.add_node(f"passage:{passage['passage_id']}", kind="statute_passage", document_id=document["document_id"])
        graph.add_edge(
            f"section:{section}",
            f"passage:{passage['passage_id']}",
            relation="text_in",
            heading_offset_start=start,
            heading_offset_end=end,
            heading=" ".join(document["text"][start:end].split()),
        )


def build_graph(documents: list[dict], passages: list[dict]) -> nx.DiGraph:
    graph = nx.DiGraph()
    by_document: dict[str, list[dict]] = {}
    for p in passages:
        by_document.setdefault(p["document_id"], []).append(p)
    for document in documents:
        add = add_statute if document["document_type"] == "statutory_extract" else add_judgment
        add(graph, document, by_document[document["document_id"]])
    return graph


def save_graph(graph: nx.DiGraph) -> None:
    GRAPH.write_text(
        json.dumps(nx.node_link_data(graph, edges="edges"), ensure_ascii=False, indent=1), encoding="utf-8"
    )


@lru_cache(maxsize=1)
def load_graph() -> nx.DiGraph:
    return nx.node_link_graph(json.loads(GRAPH.read_text(encoding="utf-8")), edges="edges")


def query_sections(query: str) -> set[str]:
    return {m.section for m in section_mentions(query, "query")}


def candidate_sections(graph: nx.DiGraph, query: str, hybrid_ids: list[str]) -> dict[str, dict]:
    sections = {s: {"from_query": True, "documents": []} for s in query_sections(query)}
    documents = list(dict.fromkeys(pid.split("::")[0] for pid in hybrid_ids[:GRAPH_TOP_PASSAGES]))
    for document_id in documents:
        node = f"doc:{document_id}"
        if node not in graph:
            continue
        for _, section_node in graph.out_edges(node):
            entry = sections.setdefault(section_node.removeprefix("section:"), {"from_query": False, "documents": []})
            entry["documents"].append(document_id)
    return sections


def statute_paths(graph: nx.DiGraph, sections: dict[str, dict]) -> list[dict]:
    paths = []
    for section, origin in sections.items():
        node = f"section:{section}"
        targets = list(graph.successors(node)) if node in graph else []
        if not targets:
            log.info(
                f"unsuccessful path: {section} (from {'query' if origin['from_query'] else origin['documents']}) "
                f"has no text_in edge; the section is not in any supplied statute extract"
            )
        for target in targets:
            # Query mentions rank first, then sections cited by more of the top documents.
            score = (1 if origin["from_query"] else 0) * 100 + len(origin["documents"])
            paths.append(
                {
                    "section": section,
                    "passage_id": target.removeprefix("passage:"),
                    "score": score,
                    "from_query": origin["from_query"],
                    "via_documents": origin["documents"],
                }
            )
    return sorted(paths, key=lambda p: (-p["score"], p["passage_id"]))


def graph_ranking(query: str, hybrid_ids: list[str], candidate_ids: set[str], matter_id: str) -> list[dict]:
    graph = load_graph()
    paths = statute_paths(graph, candidate_sections(graph, query, hybrid_ids))
    # Graph results pass the same filters and client visibility as hybrid; corpus passages are shared.
    allowed = [p for p in paths if p["passage_id"] in candidate_ids and can_see(SHARED, matter_id)]
    return list({p["passage_id"]: p for p in allowed}.values())


def fuse(hybrid: list[tuple[str, float]], graph_ids: list[str], k: int) -> list[tuple[str, float]]:
    fused: dict[str, float] = {}
    for ranking in ([pid for pid, _ in hybrid], graph_ids):
        for position, pid in enumerate(ranking, start=1):
            fused[pid] = fused.get(pid, 0.0) + 1 / (RRF_K + position)
    return sorted(fused.items(), key=lambda item: (-item[1], item[0]))[:k]


def graph_search(query: str, filters: dict, matter_id: str, k: int = 5) -> tuple[list[dict], list[dict]]:
    candidate_ids, _ = apply_filters(load_passages(), **filters)
    hybrid = rank("hybrid", query, candidate_ids, POOL)
    paths = graph_ranking(query, [pid for pid, _ in hybrid], set(candidate_ids), matter_id)
    fused = fuse(hybrid, [p["passage_id"] for p in paths], k)
    return [to_result(pid, n, score, "hybrid+graph") for n, (pid, score) in enumerate(fused, start=1)], paths


def path_details(path: dict) -> dict:
    graph = load_graph()
    section_node = f"section:{path['section']}"
    text_in = graph.get_edge_data(section_node, f"passage:{path['passage_id']}")
    mentions = [
        {"document_id": d, "supports": graph.get_edge_data(f"doc:{d}", section_node)["supports"]}
        for d in path["via_documents"]
    ]
    return {
        **path,
        "heading": text_in["heading"],
        "heading_offsets": [text_in["heading_offset_start"], text_in["heading_offset_end"]],
        "mentions": mentions,
    }
