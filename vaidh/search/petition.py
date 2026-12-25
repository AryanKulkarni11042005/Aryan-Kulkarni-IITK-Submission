import re
import unicodedata
from dataclasses import dataclass, field

from vaidh.core.access import visible_versions
from vaidh.core.registry import Registry
from vaidh.ingest.extract import read_page

PAGE = 1
SENTENCE_BREAK = re.compile(r"(?<=[.?!])\s+")
PARAGRAPH_MARKER = re.compile(r"^[A-Z]\d+\.$")
TRIGGER_CUES = (
    "requests research",
    "whether",
    "disputes",
    "denies",
    "demanded",
    "no-dues",
    "full and final",
    "voluntary",
    "pressure",
    "arbitration",
)
ISSUE = re.compile(r"research on whether (?P<issue>[^.]+)\.")
DISPUTED = re.compile(r"disputes that (?P<clause>[^.]+?)(?: and |\.)")
DENIED = re.compile(r"denies that (?P<clause>[^.]+?)(?: and |\.)")
BARRING_ISSUE = re.compile(r"^(?P<subject>.+?) (?:prevents|bars) (?P<object>.+)$")


@dataclass
class TriggerSentence:
    text: str
    page: int
    offset_start: int
    offset_end: int
    cues: list[str]


@dataclass
class PetitionQuestion:
    question: str | None
    document_id: str
    version_id: str
    triggers: list[TriggerSentence] = field(default_factory=list)
    client_position: str | None = None


def sentence_spans(text: str) -> list[tuple[int, int]]:
    spans, start = [], 0
    for match in [*SENTENCE_BREAK.finditer(text), None]:
        end = match.start() if match else len(text)
        piece = text[start:end].strip()
        if piece and not PARAGRAPH_MARKER.match(piece):
            offset = text.index(piece, start)
            spans.append((offset, offset + len(piece)))
        start = match.end() if match else len(text)
    return spans


def normalise(text: str) -> str:
    # NFKC turns PDF ligatures such as "ﬁ" back into "fi", so the question matches corpus spelling.
    return " ".join(unicodedata.normalize("NFKC", text).split())


def find_triggers(text: str) -> list[TriggerSentence]:
    triggers = []
    for start, end in sentence_spans(text):
        sentence = normalise(text[start:end])
        cues = [cue for cue in TRIGGER_CUES if cue in sentence.lower()]
        if cues:
            triggers.append(TriggerSentence(text[start:end], PAGE, start, end, cues))
    return triggers


def build_question(triggers: list[TriggerSentence]) -> str | None:
    joined = " ".join(normalise(t.text) for t in triggers)
    issue = ISSUE.search(joined)
    if not issue:
        return f"Find law on: {normalise(triggers[0].text)}" if triggers else None
    conditions = [f"it is disputed that {m['clause']}" for m in DISPUTED.finditer(joined)]
    conditions += [f"it is denied that {m['clause']}" for m in DENIED.finditer(joined)]
    question = f"Find law on whether {issue['issue']}"
    if conditions:
        question += ", where " + " and ".join(conditions)
    return question + "."


def client_position(triggers: list[TriggerSentence]) -> str | None:
    issue = ISSUE.search(" ".join(normalise(t.text) for t in triggers))
    barring = BARRING_ISSUE.match(issue["issue"]) if issue else None
    if not barring:
        return None
    # The petitioner disputes the certificate, so its side of "whether X prevents Y" is that X does not bar Y.
    subject = barring["subject"]
    return f"{subject[0].upper()}{subject[1:]} does not bar {barring['object']}"


def petition_version(registry: Registry, matter_id: str, document_id: str):
    active = registry.active_version(document_id)
    for version in visible_versions(registry, matter_id):
        if version.document_id == document_id and version.version_id == active:
            return version
    raise PermissionError(f"{document_id} is not visible to {matter_id}")


def derive_petition_question(registry: Registry, matter_id: str, document_id: str) -> PetitionQuestion:
    version = petition_version(registry, matter_id, document_id)
    page = read_page(version.path, PAGE, version.language)
    triggers = find_triggers(page.text)
    return PetitionQuestion(
        build_question(triggers), version.document_id, version.version_id, triggers, client_position(triggers)
    )
