"""
Testy na żywo: wymagają działającej Ollamy z modelami z .env (domyślnie llama3 i nomic-embed-text).
Domyślnie są pomijane; uruchomienie:  RPG_LIVE_TESTS=1 pytest tests/live -q   (w PowerShellu: $env:RPG_LIVE_TESTS=1)
"""
import json
import os
import urllib.request

import pytest
from dotenv import load_dotenv

load_dotenv()

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3")
OLLAMA_EMBEDDING_MODEL = os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text")


def _ollama_models() -> set[str]:
    try:
        with urllib.request.urlopen(f"{OLLAMA_BASE_URL}/api/tags", timeout=3) as response:
            return {m["name"] for m in json.load(response).get("models", [])}
    except Exception:
        return set()


@pytest.fixture(scope="session", autouse=True)
def require_live_ollama():
    if os.getenv("RPG_LIVE_TESTS") != "1":
        pytest.skip("Testy na żywo są wyłączone (ustaw RPG_LIVE_TESTS=1)")
    models = _ollama_models()
    missing = [m for m in (OLLAMA_MODEL, OLLAMA_EMBEDDING_MODEL) if not any(n.startswith(m) for n in models)]
    if missing:
        pytest.skip(f"Ollama niedostępna lub brak modeli: {', '.join(missing)}")


@pytest.fixture(scope="session")
def llm():
    from llama_index.llms.ollama import Ollama

    return Ollama(model=OLLAMA_MODEL, base_url=OLLAMA_BASE_URL, request_timeout=300.0)


@pytest.fixture(scope="session")
def embed_model():
    from llama_index.embeddings.ollama import OllamaEmbedding

    return OllamaEmbedding(model_name=OLLAMA_EMBEDDING_MODEL, base_url=OLLAMA_BASE_URL)


@pytest.fixture
def orchestrator(llm, embed_model, tmp_path, monkeypatch):
    """Orkiestrator z dziennikiem w katalogu tymczasowym (nie rusza data/chronicle)."""
    from src.orchestrator import GameOrchestrator
    from src.rags.chronicle_rag import ChronicleRAG

    monkeypatch.setattr(ChronicleRAG, "DATA_DIR", str(tmp_path))
    monkeypatch.setattr(ChronicleRAG, "JOURNAL_FILE", str(tmp_path / "journal.json"))
    return GameOrchestrator(llm=llm, embed_model=embed_model, seed=1)
