"""Hooks for the unmodified MemoryAgentBench loader and BM25 agent."""

import io
import re
from contextlib import redirect_stdout
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import nltk
import pyarrow.parquet as pq
from datasets import Dataset
from tokenizers import Tokenizer

from .data import DATA_REPO, NLTK_DATA, PARQUET, SPLIT, TOKENIZER, verify
from .llm_backend import ChatBackend
from .memory import Record, analyze
from .retrieval import MemoryIndex, pack_memory
from .upstream import enable_upstream

enable_upstream()

import agent as vendor_agent
from conversation_creator import ConversationCreator
from utils import eval_data_utils, eval_other_utils
from utils.templates import get_template

AGENT_NAME = "Simple_rag_bm25"
LABEL_TEXT = re.compile(r"\blabel:\s*(\d+)\b", re.I)


class QwenTokenizer:
    """Use the pinned Qwen vocabulary for chunks, packing and prompt preflight."""

    def __init__(self, path: Path = TOKENIZER, *, ollama_template: bool = True):
        if path == TOKENIZER:
            verify(path)
        self.engine = Tokenizer.from_file(str(path))
        self.ollama_template = ollama_template

    def encode(self, text, **_):
        """Provide the tiktoken-shaped encoder interface used by the vendor."""
        return self.engine.encode(text, add_special_tokens=False).ids

    def count(self, text: str) -> int:
        return len(self.encode(text))

    def count_batch(self, strings: list[str]) -> list[int]:
        return [len(item.ids) for item in self.engine.encode_batch(strings, add_special_tokens=False)]

    def count_chat(self, messages: list[dict]) -> int:
        # The pinned Ollama template adds /no_think to the final user message.
        rendered = "".join(
            f"<|im_start|>{message['role']}\n{message['content']}"
            + (" /no_think" if self.ollama_template and index == len(messages) - 1
               and message["role"] == "user" else "")
            + "<|im_end|>\n"
            for index, message in enumerate(messages)
        )
        rendered += "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        return self.count(rendered)


@dataclass(frozen=True)
class Query:
    text: str
    formatted: str
    answer: list[str]
    qa_pair_id: str


@dataclass(frozen=True)
class Conversation:
    text: str
    queries: tuple[Query, ...]


def load_conversations(dataset_config: dict, raw_split: Dataset) -> tuple[ConversationCreator, list[Conversation]]:
    """Inject the pinned local parquet at the vendor's dataset-loading boundary."""
    def pinned_loader(name, *, split, revision):
        if (name, split, revision) != (DATA_REPO, SPLIT, "main"):
            raise ValueError(f"Unexpected upstream dataset request {(name, split, revision)}")
        return raw_split

    with patch.object(eval_data_utils, "load_dataset", pinned_loader):
        creator = ConversationCreator({"agent_name": AGENT_NAME}, dataset_config)
    rows = [row for row in raw_split if row["metadata"]["source"] == dataset_config["sub_dataset"]]
    conversations = []
    for row, context, pairs in zip(rows, creator.contexts, creator.get_query_and_answers(), strict=True):
        if row["context"] != context:
            raise ValueError("Upstream changed the ordering of TTL contexts")
        queries = []
        for text, expected_id, (formatted, answer, qa_id) in zip(
            row["questions"], row["metadata"]["qa_pair_ids"], pairs, strict=True
        ):
            if expected_id != qa_id or not formatted or not answer:
                raise ValueError(f"Invalid upstream query {expected_id}")
            queries.append(Query(text, formatted, answer, qa_id))
        conversations.append(Conversation(context, tuple(queries)))
    return creator, conversations


def read_split() -> Dataset:
    verify(PARQUET)
    return Dataset(pq.read_table(PARQUET))


def vendor_chunks(creator: ConversationCreator, tokenizer: QwenTokenizer) -> list[list[Record]]:
    """Run the vendor chunker with prepared Punkt data and the Qwen tokenizer."""
    with patch.object(nltk.data, "path", [str(NLTK_DATA)]):
        sentences = nltk.tokenize.PunktTokenizer("english")
    nltk_offline = SimpleNamespace(download=lambda *_args, **_kwargs: True, sent_tokenize=sentences.tokenize)
    qwen_encoding = SimpleNamespace(encoding_for_model=lambda _: tokenizer)
    with (
        patch.object(nltk.redos, "DEFAULT_TIMEOUT", 30.0),
        patch.object(eval_other_utils, "nltk", nltk_offline),
        patch.object(eval_other_utils, "tiktoken", qwen_encoding),
    ):
        context_chunks = creator.get_chunks()
    return [
        [
            Record(
                f"chunk:{position}", chunk, analyze(chunk), None, chunk, position,
                tuple(dict.fromkeys(LABEL_TEXT.findall(chunk))),
            )
            for position, chunk in enumerate(chunks) if chunk.strip()
        ]
        for chunks in context_chunks
    ]


class RetrievalFailure(RuntimeError):
    """No complete retrieved unit could be placed in the allotted prompt."""


class LocalBM25Agent(vendor_agent.AgentWrapper):
    """Feed budgeted passages and local chat completions to the vendor BM25 flow."""

    def __init__(self, dataset_config, backend: ChatBackend, tokenizer: QwenTokenizer,
                 memory_budget: int, index: MemoryIndex, alpha: float):
        settings = backend.settings
        agent_config = {
            "agent_name": AGENT_NAME,
            "model": settings.model_id,
            "temperature": settings.temperature,
            "input_length_limit": settings.max_context,
            "buffer_length": 32,
            "output_dir": "",
            "retrieve_num": 10,
        }
        with patch.object(vendor_agent, "tiktoken", SimpleNamespace(encoding_for_model=lambda _: tokenizer)):
            super().__init__(agent_config, dataset_config, load_agent_from=None)
        self.backend = backend
        self.backend.generation_limit = self.max_tokens
        self.backend.prompt_counter = tokenizer.count_chat
        self.index = index
        self.alpha = alpha
        self.memory_budget = memory_budget
        self.raw_tokens = []
        self.system_message = get_template(self.sub_dataset, "system", self.agent_name)
        self.bm25_retriever = self
        self.clean_query = ""
        self.formatted_query = ""
        self.selected: list[Record] = []
        self.selected_groups: tuple[str, ...] = ()
        self.selected_tokens = 0

    def _create_oai_client(self):
        return self.backend

    def observe(self, records: list[Record]) -> None:
        """Replay an observed block through the upstream memorization entry point."""
        for record in records:
            self.send_message(record, memorizing=True)
        self.index.rebuild()
        self.raw_tokens = []

    def _handle_rag_agent(self, message, memorizing, query_id, context_id):
        if memorizing:
            self.index.observe((message,))
            return ""
        return super()._handle_rag_agent(message, memorizing, query_id, context_id)

    def _extract_retrieval_query(self, message):
        return self.clean_query

    def _process_rag_query(self, message, query_id, context_id):
        # The index is supplied up front and checkpointed outside vendor output paths.
        self.context_id = context_id
        return self._handle_bm25_rag(message, context_id, self.tokenizer)

    def get_relevant_documents(self, query: str) -> list:
        """Adapt the legacy retriever contract, preserving vendor prompt assembly."""
        order, self.selected_groups = self.index.rank(query, self.alpha)
        question_only = eval_data_utils.format_chat(self.formatted_query, system_message=self.system_message)
        remaining = self.input_length_limit - self.tokenizer.count_chat(question_only) - 4
        if remaining < 1:
            raise RetrievalFailure("Question and generation reserve exceed the context window")
        self.selected, self.selected_tokens = pack_memory(
            self.index.records, order, min(remaining, self.memory_budget), self.tokenizer.count, self.raw_tokens
        )
        if not self.selected:
            raise RetrievalFailure("No complete retrieved unit fits within the memory budget")
        return [SimpleNamespace(page_content=item.raw_record) for item in self.selected]

    def answer(self, text: str, formatted: str, context_id: int, query_id: int) -> dict:
        """Send a question and return the upstream result with retrieval diagnostics."""
        if not self.raw_tokens:
            self.raw_tokens = self.tokenizer.count_batch([record.raw_record for record in self.index.records])
        self.clean_query = text
        self.formatted_query = formatted
        self.selected = []
        self.selected_groups = ()
        self.selected_tokens = 0
        with redirect_stdout(io.StringIO()):
            outcome = self.send_message(formatted, context_id=context_id, query_id=query_id)
        outcome.pop("retrieval_context")
        outcome.update(
            retrieved_ids=[record.record_id for record in self.selected],
            retrieved_groups=sorted({group for record in self.selected for group in record.groups}),
            selected_groups=self.selected_groups,
            memory_tokens=self.selected_tokens,
            server_stats=self.backend.last_stats,
        )
        return outcome
