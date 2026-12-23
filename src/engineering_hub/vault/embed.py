"""Embedders for vault passages (local only: nothing leaves the machine).

:class:`OllamaVaultEmbedder` talks to the Ollama server the Hub already uses
(``ollama.host`` / ``ollama.embed_model``, default ``nomic-embed-text``).  It
sends passages in batches to ``/api/embed`` (falling back to one at a time on
``/api/embeddings`` for old Ollama versions) and adds the task prefixes that
nomic models are trained with: ``search_document:`` for passages and
``search_query:`` for queries.

Anything with ``model``, ``embed_documents`` and ``embed_query`` works as a
:class:`VaultEmbedder`, for tests or another backend.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Protocol

import requests

logger = logging.getLogger(__name__)

# Task prefixes for models trained with them (nomic-embed-text v1/v1.5).
_PREFIXES: dict[str, tuple[str, str]] = {
    "nomic": ("search_document: ", "search_query: "),
}


class VaultEmbedder(Protocol):
    model: str

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class EmbedderUnavailable(RuntimeError):
    """The embedding backend can't be reached or doesn't have the model."""


class OllamaVaultEmbedder:
    """Batch embeddings from a local Ollama server."""

    def __init__(
        self,
        model: str = "nomic-embed-text",
        host: str = "http://localhost:11434",
        timeout: float = 120.0,
    ) -> None:
        self.model = model
        self.host = host.rstrip("/")
        self.timeout = timeout
        doc, query = next(
            (v for k, v in _PREFIXES.items() if k in model.lower()), ("", "")
        )
        self.doc_prefix, self.query_prefix = doc, query
        self._batch_api = True

    # ---------------------------------------------------------------- api

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed([self.doc_prefix + (t.strip() or ".") for t in texts])

    def embed_query(self, text: str) -> list[float]:
        return self._embed([self.query_prefix + (text.strip() or ".")])[0]

    def is_available(self) -> bool:
        """True when Ollama answers and has the model pulled. Never raises."""
        try:
            resp = requests.get(f"{self.host}/api/tags", timeout=3)
            names = [m.get("name", "") for m in resp.json().get("models", [])]
        except Exception:
            return False
        base = self.model.split(":", 1)[0]
        return any(n == self.model or n.split(":", 1)[0] == base for n in names)

    # ----------------------------------------------------------- internals

    def _post(self, path: str, body: dict[str, Any]) -> requests.Response:
        try:
            return requests.post(f"{self.host}{path}", json=body, timeout=self.timeout)
        except requests.RequestException as exc:
            raise EmbedderUnavailable(f"Cannot reach Ollama at {self.host}: {exc}") from exc

    def _embed(self, inputs: list[str]) -> list[list[float]]:
        if self._batch_api:
            resp = self._post("/api/embed", {"model": self.model, "input": inputs})
            if resp.status_code == 404 and "model" not in resp.text.lower():
                self._batch_api = False  # Ollama older than 0.3: no /api/embed
            else:
                self._raise_for(resp)
                out = resp.json().get("embeddings")
                if not out or len(out) != len(inputs):
                    raise EmbedderUnavailable(f"Unexpected Ollama response: {resp.text[:200]}")
                return out
        vecs = []
        for text in inputs:
            resp = self._post("/api/embeddings", {"model": self.model, "prompt": text})
            self._raise_for(resp)
            vecs.append(resp.json()["embedding"])
        return vecs

    def _raise_for(self, resp: requests.Response) -> None:
        if resp.status_code == 404:
            raise EmbedderUnavailable(
                f"Ollama model {self.model!r} not found. Pull it: ollama pull {self.model}"
            )
        if resp.status_code >= 400:
            raise EmbedderUnavailable(f"Ollama error {resp.status_code}: {resp.text[:200]}")


def embedder_from_settings(settings: Any) -> OllamaVaultEmbedder | None:
    """The vault embedder from Hub settings, or None when turned off.

    ``ENGINEERING_HUB_VAULT_EMBED=0`` turns semantic search off; search then
    stays full-text only.
    """
    if os.environ.get("ENGINEERING_HUB_VAULT_EMBED", "1").strip().lower() in ("0", "false", "no"):
        return None
    return OllamaVaultEmbedder(
        model=getattr(settings, "ollama_embed_model", None) or "nomic-embed-text",
        host=getattr(settings, "ollama_host", None) or "http://localhost:11434",
    )
