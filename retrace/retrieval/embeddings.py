"""Embedding backends. The default (LSA) is fully offline and deterministic."""

from __future__ import annotations

import json
import os
import urllib.request
from typing import TYPE_CHECKING, Protocol

import numpy as np

from ..text import tokenize

if TYPE_CHECKING:  # for type hints only; not imported at run time
    from sklearn.decomposition import TruncatedSVD


class Embedder(Protocol):
    name: str

    def fit(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


def _l2(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=-1, keepdims=True)
    return m / np.maximum(norms, 1e-12)


class LsaEmbedder:
    """TF-IDF projected onto a low-rank latent space (truncated SVD).

    A real dense baseline: it captures co-occurrence ("PTO" near "vacation") but blurs
    exact terms, which is precisely the failure profile dense retrievers tend to have.
    """

    name = "lsa"

    def __init__(self, dims: int = 64) -> None:
        # scikit-learn takes about half a second to import, so it is loaded here,
        # when an embedder is actually built, not when Retrace starts. Commands
        # such as --help, list and show never pay for it.
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.dims = dims
        self.vectorizer = TfidfVectorizer(
            tokenizer=tokenize, lowercase=False, token_pattern=None, sublinear_tf=True
        )
        self.svd: TruncatedSVD | None = None

    def fit(self, texts: list[str]) -> np.ndarray:
        from sklearn.decomposition import TruncatedSVD

        x = self.vectorizer.fit_transform(texts)
        dims = max(1, min(self.dims, x.shape[1] - 1, x.shape[0] - 1))
        self.svd = TruncatedSVD(n_components=dims, algorithm="arpack", random_state=0)
        return _l2(self.svd.fit_transform(x))

    def embed_query(self, text: str) -> np.ndarray:
        assert self.svd is not None, "fit() first"
        return _l2(self.svd.transform(self.vectorizer.transform([text])))[0]


class OpenAICompatibleEmbedder:
    """Any OpenAI-compatible /embeddings endpoint (hosted or a local server such as Ollama)."""

    name = "openai"

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        batch_size: int = 64,
    ) -> None:
        self.base_url = (base_url or os.environ.get("RETRACE_EMBED_BASE_URL", "")).rstrip("/")
        self.api_key = api_key or os.environ.get("RETRACE_EMBED_API_KEY", "")
        self.model = model or os.environ.get("RETRACE_EMBED_MODEL", "")
        self.batch_size = batch_size
        if not self.base_url or not self.model:
            raise RuntimeError(
                "Set RETRACE_EMBED_BASE_URL and RETRACE_EMBED_MODEL to use the openai backend."
            )

    def _embed(self, texts: list[str]) -> np.ndarray:
        out: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            body = json.dumps({"model": self.model, "input": texts[i : i + self.batch_size]})
            req = urllib.request.Request(
                f"{self.base_url}/embeddings",
                data=body.encode(),
                method="POST",
                headers={
                    "Content-Type": "application/json",
                    **({"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}),
                },
            )
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = json.loads(resp.read())["data"]
            out.extend(row["embedding"] for row in sorted(data, key=lambda r: r["index"]))
        return _l2(np.asarray(out, dtype=np.float32))

    def fit(self, texts: list[str]) -> np.ndarray:
        return self._embed(texts)

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed([text])[0]


class FastEmbedEmbedder:
    """Local ONNX embeddings via the optional `fastembed` package (downloads a model once)."""

    name = "fastembed"

    def __init__(self, model: str | None = None) -> None:
        try:
            from fastembed import TextEmbedding
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError("pip install 'retrace[fastembed]' to use this backend") from exc
        self.model = TextEmbedding(
            model or os.environ.get("RETRACE_FASTEMBED_MODEL", "BAAI/bge-small-en-v1.5")
        )

    def fit(self, texts: list[str]) -> np.ndarray:  # pragma: no cover - optional dependency
        return _l2(np.asarray(list(self.model.embed(texts)), dtype=np.float32))

    def embed_query(self, text: str) -> np.ndarray:  # pragma: no cover - optional dependency
        return _l2(np.asarray(next(iter(self.model.query_embed([text]))), dtype=np.float32))
