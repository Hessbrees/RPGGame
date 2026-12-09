"""Profile postaci niezależnych (NPC) wczytywane z data/npcs/npcs.md (bez zależności od modeli)."""
import re
from dataclasses import dataclass, field
from pathlib import Path

NPC_FILE = "./data/npcs/npcs.md"

# Pola profilu w pliku (- Pole: wartość) i ich klucze.
PROFILE_FIELDS = {
    "usposobienie": "disposition",
    "charakter": "character",
    "mówi": "voice",
    "chce": "wants",
    "wie": "knows",
    "sekret": "secret",
    "przykład": "sample",
}
FIELD_LINE = re.compile(r"^[-*]\s*(?P<label>[^:]+?)\s*:\s*(?P<value>.+)$")
HEADING = re.compile(r"^##\s+(?P<name>.+?)\s*(?:[–—-]\s*(?P<role>.+?))?\s*$")


@dataclass
class NpcProfile:
    """Postać niezależna: kim jest, jak mówi, czego chce i co ukrywa."""

    name: str
    role: str = ""
    description: str = ""
    disposition: str = "neutralny"   # wrogi / nieufny / neutralny / przychylny
    character: str = ""
    voice: str = ""
    wants: str = ""
    knows: str = ""
    secret: str = ""
    sample: str = ""
    extra: dict = field(default_factory=dict)

    @property
    def short_name(self) -> str:
        """Imię do zapisu rozmowy ("Szeptucha Maru" -> "Maru", "Grisk Jednooki" -> "Grisk")."""
        words = self.name.split()
        if len(words) > 1 and words[0][:1].isupper() and words[0].lower() in {"szeptucha", "mistrz", "brat", "siostra"}:
            return words[-1]
        return words[0] if words else self.name

    def label(self) -> str:
        return f"{self.name} – {self.role}" if self.role else self.name

    def card(self, reveal: bool = True) -> str:
        """
        Opis dla modelu grającego tę postać (bez nagłówka). Bez `reveal` karta nie zawiera tego, co postać wie:
        model i tak zdradzał wiedzę za darmo, mimo zakazu w prompcie (Maru wskazała kamień w pierwszej kwestii).
        """
        knows = self.knows if reveal else (
            "nic nie zdradzasz - drużyna niczego nie zaoferowała ani nie przeszła testu; zbywasz ich, "
            "żądasz zapłaty albo kpisz" if self.knows else "")
        lines = [
            ("Kim jest", self.description),
            ("Nastawienie do drużyny", self.disposition),
            ("Charakter", self.character),
            ("Sposób mówienia", self.voice),
            ("Czego chce", self.wants),
            ("Co wie (zdradza tylko za coś w zamian, pod presją albo po udanym teście drużyny)", knows),
            ("Sekret (nigdy nie zdradzaj go wprost)", self.secret),
            ("Tak mówi, np.", self.sample),
        ]
        return "\n".join(f"{label}: {value}" for label, value in lines if value)


def parse_npc_profiles(text: str) -> list[NpcProfile]:
    profiles: list[NpcProfile] = []
    current: NpcProfile | None = None
    description: list[str] = []

    def close():
        if current is not None:
            current.description = " ".join(" ".join(description).split())
            profiles.append(current)

    for line in text.splitlines():
        heading = HEADING.match(line)
        if heading and not line.startswith("###"):
            close()
            current = NpcProfile(name=heading["name"].strip(), role=(heading["role"] or "").strip())
            description = []
            continue
        if current is None:
            continue
        field_line = FIELD_LINE.match(line.strip())
        if field_line:
            key = PROFILE_FIELDS.get(field_line["label"].strip().lower())
            if key:
                setattr(current, key, field_line["value"].strip())
            else:
                current.extra[field_line["label"].strip()] = field_line["value"].strip()
        elif line.strip():
            description.append(line.strip())
    close()
    return profiles


def load_npc_profiles(path: str = NPC_FILE) -> dict[str, NpcProfile]:
    """Profile NPC po pełnym imieniu (małe litery); pusty słownik, gdy brak pliku."""
    file = Path(path)
    if not file.is_file():
        return {}
    return {p.name.lower(): p for p in parse_npc_profiles(file.read_text(encoding="utf-8"))}


def find_profile(name: str, profiles: dict[str, NpcProfile]) -> NpcProfile:
    """Profil po pełnym imieniu albo jego części ("Maru"); nieznana postać dostaje pusty profil z imieniem."""
    key = name.strip().lower()
    if key in profiles:
        return profiles[key]
    for full, profile in profiles.items():
        if key in full.split() or full.startswith(key):
            return profile
    return NpcProfile(name=name.strip())
