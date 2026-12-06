"""Pakiet RPGGame. Ciężkie moduły (llama_index, ChromaDB) ładują się dopiero przy pierwszym użyciu."""
from importlib import import_module

_LAZY = {
    "GameOrchestrator": "src.orchestrator",
    "LoreRAG": "src.rags",
    "NpcRAG": "src.rags",
    "CombatRAG": "src.rags",
}

__all__ = list(_LAZY)


def __getattr__(name: str):
    # Dzięki temu lekkie moduły (np. okno startowe, scenariusze) importują się bez ładowania modeli.
    if name in _LAZY:
        return getattr(import_module(_LAZY[name]), name)
    raise AttributeError(f"module 'src' has no attribute {name!r}")
