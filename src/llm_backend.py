"""Adapt local chat generation to the response interface used by AgentWrapper."""

import hashlib
import ipaddress
import re
import time
from dataclasses import dataclass
from types import SimpleNamespace
from urllib.parse import urlsplit

import httpx


@dataclass(frozen=True)
class BackendSettings:
    backend: str = "mock"
    protocol: str = "ollama"
    base_url: str = "http://127.0.0.1:11434"
    model_id: str = "qwen3:8b-q4_K_M"
    model_digest: str | None = "500a1f067a9f782620b40bee6f7b0c89e17ae61f686b92c24933e4ca4b2b8b41"
    quantization: str = "Q4_K_M"
    temperature: float = 0
    seed: int = 42
    max_context: int = 8192
    max_new_tokens: int = 20
    timeout: float = 180
    retries: int = 2
    batch_size: int = 1
    allow_lan: bool = False

    def __post_init__(self):
        if self.max_new_tokens < 1:
            raise ValueError("Generation token limits must be positive")
        if self.max_context <= self.max_new_tokens:
            raise ValueError("max_context must leave space for the prompt")
        if self.retries < 0 or self.timeout <= 0:
            raise ValueError("Timeout must be positive and retries nonnegative")


class InferenceError(RuntimeError):
    """A model request could not be completed after permitted retries."""

    def __init__(self, message: str, status: str = "inference_error"):
        super().__init__(message)
        self.status = status


def validate_endpoint(base_url: str, allow_lan: bool) -> None:
    """Accept loopback or explicitly authorized private addresses."""
    url = urlsplit(base_url)
    if url.scheme not in {"http", "https"} or not url.hostname or url.username or url.query or url.fragment:
        raise ValueError(f"Invalid local endpoint: {base_url}")
    if url.hostname == "localhost":
        return
    try:
        host = ipaddress.ip_address(url.hostname)
    except ValueError as exc:
        raise ValueError("Use localhost or a literal IP address for the local endpoint") from exc
    if not host.is_loopback and not (allow_lan and host.is_private and not host.is_unspecified):
        raise ValueError("Inference endpoint must be loopback or an explicitly enabled private address")


class ChatBackend:
    """Expose the chat.completions interface expected by the upstream agent."""

    def __init__(self, settings: BackendSettings):
        self.settings = settings
        self.chat = SimpleNamespace(completions=self)
        self.client = None
        self.generation_limit = settings.max_new_tokens
        self.last_stats: dict = {}
        self.prompt_counter = None
        if settings.backend not in {"mock", "local"}:
            raise ValueError(f"Unknown backend {settings.backend!r}")
        if settings.batch_size != 1:
            raise ValueError("Sequential inference requires batch_size=1")
        if settings.backend == "local":
            if settings.protocol not in {"ollama", "openai"}:
                raise ValueError(f"Unknown local protocol {settings.protocol!r}")
            validate_endpoint(settings.base_url, settings.allow_lan)
            self.client = httpx.Client(base_url=settings.base_url.rstrip("/"),
                                       timeout=settings.timeout, trust_env=False)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        if self.client is not None:
            self.client.close()

    def identity(self) -> dict:
        """Fail fast if the configured model, quantization or server is unavailable."""
        cfg = self.settings
        if self.client is None:
            return {"runtime": "mock", "synthetic": True}
        try:
            if cfg.protocol == "ollama":
                version = self.client.get("api/version").raise_for_status().json()["version"]
                models = self.client.get("api/tags").raise_for_status().json()["models"]
                model = next((item for item in models if item["name"] == cfg.model_id), None)
                if model is None:
                    raise ValueError(f"Ollama does not have {cfg.model_id}; check OLLAMA_MODELS")
                if cfg.model_digest and model["digest"] != cfg.model_digest:
                    raise ValueError(f"Ollama returned unexpected model digest {model['digest']}")
                quantization = model["details"]["quantization_level"]
                if quantization != cfg.quantization:
                    raise ValueError(f"Ollama returned unexpected quantization {quantization}")
                return {
                    "runtime": "ollama", "version": version, "digest": model["digest"],
                    "quantization": quantization, "size_bytes": model["size"],
                }
            models = self.client.get("models").raise_for_status().json()["data"]
            if not any(model["id"] == cfg.model_id for model in models):
                raise ValueError(f"Local chat endpoint does not have {cfg.model_id}")
            if not cfg.model_digest:
                raise ValueError("Record an immutable model digest for the local OpenAI-compatible server")
            return {"runtime": "openai-compatible", "declared_digest": cfg.model_digest}
        except (httpx.HTTPError, KeyError) as exc:
            raise InferenceError(f"Can't verify {cfg.base_url} and {cfg.model_id}: {exc}") from exc

    def placement(self) -> dict:
        """Record the loaded context and VRAM placement when Ollama exposes them."""
        if self.client is None or self.settings.protocol != "ollama":
            return {}
        models = self.client.get("api/ps").raise_for_status().json()["models"]
        return next(
            ({key: model.get(key) for key in ("size", "size_vram", "context_length")}
             for model in models if model["name"] == self.settings.model_id),
            {},
        )

    def _mock_content(self, content: str) -> str:
        found = re.search(r"(?im)^label:\s*(\d+)\s*$", content)
        if found:
            return "label: " + found[1]
        digest = hashlib.sha256(content.encode()).digest()
        return f"label: {digest[0] % 7}"

    def create(self, *, model: str, messages: list[dict], temperature: float,
               max_tokens: int | None = None):
        """Return the choices and usage fields consumed by unmodified upstream."""
        self.last_stats = {}
        limit = max_tokens or self.generation_limit
        if self.prompt_counter is not None:
            estimated = self.prompt_counter(messages)
            self.last_stats["estimated_input_len"] = estimated
            if estimated + limit > self.settings.max_context:
                raise InferenceError("Rendered prompt and answer exceed max_context", "retrieval_failed")
        if self.client is None:
            content = self._mock_content(messages[-1]["content"])
            return self._response(content, None, None)

        base = {"model": model, "messages": messages, "stream": False}
        if self.settings.protocol == "ollama":
            endpoint = "api/chat"
            body = {
                **base, "think": False, "keep_alive": "15m",
                "options": {
                    "temperature": temperature, "seed": self.settings.seed,
                    "num_ctx": self.settings.max_context, "num_predict": limit,
                },
            }
        else:
            endpoint = "chat/completions"
            body = {**base, "temperature": temperature, "seed": self.settings.seed, "max_tokens": limit}
        payload = self._post(endpoint, body)
        return self._parse_response(endpoint, payload)

    def _parse_response(self, endpoint: str, payload: dict):
        try:
            if self.settings.protocol == "ollama":
                if not payload["done"] or payload["message"].get("thinking"):
                    raise ValueError("Ollama response was incomplete or returned thinking")
                self.last_stats.update({
                    key: payload.get(key) for key in (
                        "prompt_eval_cached_count", "prompt_eval_duration", "eval_duration",
                        "load_duration", "total_duration", "done_reason",
                    )
                })
                return self._response(payload["message"]["content"], payload["prompt_eval_count"], payload["eval_count"])
            usage = payload.get("usage") or {}
            choice = payload["choices"][0]
            self.last_stats["done_reason"] = choice.get("finish_reason")
            return self._response(choice["message"]["content"], usage.get("prompt_tokens"), usage.get("completion_tokens"))
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise InferenceError(f"Malformed local chat response from {endpoint}: {exc}") from exc

    def _post(self, endpoint: str, body: dict) -> dict:
        for attempt in range(self.settings.retries + 1):
            try:
                payload = self.client.post(endpoint, json=body).raise_for_status().json()
                self.last_stats["requests"] = attempt + 1
                return payload
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code < 500 and exc.response.status_code != 429:
                    raise InferenceError(f"Local endpoint rejected request: {exc.response.text[:350]}") from exc
                error = exc
            except httpx.TransportError as exc:
                error = exc
            except ValueError as exc:
                raise InferenceError("Local endpoint returned invalid JSON") from exc
            if attempt < self.settings.retries:
                time.sleep(2**attempt)
        status = "timeout" if isinstance(error, httpx.TimeoutException) else "inference_error"
        raise InferenceError(f"{endpoint}: {type(error).__name__}: {error}", status) from error

    @staticmethod
    def _response(content, input_tokens, output_tokens):
        if not isinstance(content, str):
            raise ValueError("Chat content is not a string")
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
            usage=SimpleNamespace(prompt_tokens=input_tokens, completion_tokens=output_tokens),
        )
