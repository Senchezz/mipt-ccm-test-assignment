"""Parse the observed TTL stream into complete demonstrations."""

import re
import unicodedata
from dataclasses import dataclass
from urllib.parse import unquote

WORDS = re.compile(r"[^\W_]+(?:['’][^\W_]+)?", re.UNICODE)
MARKUP = re.compile(r"\blabel:\s*[+-]?\d+", re.I)
MCC_RECORD = re.compile(r"(?s)(?P<text>.+)\nlabel:[ \t]*(?P<label>\d+)[ \t]*")


def analyze(text: str) -> tuple[str, ...]:
    """Return the shared lexical terms, without data-format markers."""
    normalized = unicodedata.normalize("NFKC", unquote(text)).casefold().replace("’", "'")
    return tuple(WORDS.findall(MARKUP.sub(" ", normalized)))


@dataclass(frozen=True)
class Record:
    record_id: str
    text: str
    tokens: tuple[str, ...]
    label: str | None
    raw_record: str
    stream_position: int
    groups: tuple[str, ...]


def parse_mcc(context: str) -> list[Record]:
    """Require all the text between separators to be an intact labeled item."""
    records = []
    for position, raw in enumerate(context.split("\n\n")):
        match = MCC_RECORD.fullmatch(raw)
        if match is None:
            raise ValueError(f"Invalid MCC record at stream position {position}")
        text, label = match["text"], match["label"]
        record = Record(
            record_id=str(position),
            text=text,
            tokens=analyze(text),
            label=label,
            raw_record=raw,
            stream_position=position,
            groups=(label,),
        )
        records.append(record)
    return records
