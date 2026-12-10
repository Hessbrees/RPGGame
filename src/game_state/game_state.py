from dataclasses import dataclass, field
from enum import Enum


class ConversationMode(str, Enum):
    FREE = "swobodna"       # Gracze rozmawiają swobodnie
    TURN_BASED = "turowa"   # Mistrz gry prowadzi konkretną scenę (walka, dialog, sprawdzenie)


class GameVibe(str, Enum):
    CHAOTIC = "chaotyczna"
    HARD = "trudna"
    CALM = "spokojna"
    BALANCED = "zrównoważona"


MIN_DIFFICULTY = 0.5
MAX_DIFFICULTY = 2.0


def player_condition(hp: int, active: bool = True, max_hp: int = 100) -> str:
    """Słowny opis kondycji bohatera (dla narratora; liczby same w sobie nic mu nie mówią)."""
    if not active or hp <= 0:
        return "nieprzytomny, leży na ziemi"
    ratio = hp / max_hp
    if ratio >= 1:
        return "bez ran, w pełni sił"
    if ratio >= 0.75:
        return "lekko ranny, przytomny, stoi pewnie"
    if ratio >= 0.4:
        return "ranny, przytomny, walczy dalej"
    return "ciężko ranny, przytomny, ledwo stoi"


def enemy_condition(hp: int, max_hp: int) -> str:
    if hp >= max_hp:
        return "nietknięty"
    ratio = hp / max_hp if max_hp else 0
    if ratio >= 0.5:
        return "draśnięty, walczy dalej"
    return "ciężko ranny, ale wciąż walczy"


@dataclass
class PlayerState:
    """Stan pojedynczego gracza."""
    name: str
    persona: dict = field(default_factory=dict)
    hp: int = 100
    inventory: list = field(default_factory=list)
    active: bool = True
    ac: int = 12                 # klasa pancerza
    attack_bonus: int = 2        # bonus do rzutu ataku k20
    damage_bonus: int = 0        # stały bonus do obrażeń (skala HP 100)
    defending: bool = False      # postawa obronna: +4 AC do następnej akcji gracza
    evading: bool = False        # udana ucieczka: wrogowie nie mogą go trafić w tej rundzie


@dataclass
class NpcState:
    """NPC lub wróg w świecie gry (statystyki walki liczone w kodzie)."""
    name: str
    description: str = ""
    hp: int = 20
    max_hp: int = 20
    ac: int = 12
    attack_bonus: int = 2
    damage: str = "1k6"          # kość obrażeń, np. "1k8+4"
    damage_mult: float = 1.0     # mnożnik z poziomu trudności
    hostile: bool = True
    active: bool = True
    kind: str = ""               # klucz szablonu (goblin, wilk...) - m.in. do opisu na ilustracjach
    status: str = ""             # "uciekł" albo "poddał się" (złamane morale); "" = walczy albo padł


@dataclass
class GameState:
    """
    Zarządza stanem całej rozgrywki.
    Odpowiada za:
    - Śledzenie aktualnego stanu gry i tury.
    - Zarządzanie poziomem trudności (vibe).
    - Przechowywanie zmiennych wpływających na poziom trudności.
    - Ukrywanie informacji niedostępnych dla graczy.
    """

    scenario: str = ""
    vibe: GameVibe = GameVibe.BALANCED
    conversation_mode: ConversationMode = ConversationMode.FREE
    current_turn: int = 0
    players: list[PlayerState] = field(default_factory=list)
    active_npcs: list[NpcState] = field(default_factory=list)
    difficulty: float = 1.0          # mnożnik trudności (0.5 – łatwa, 2.0 – bardzo trudna)
    hidden_info: dict = field(default_factory=dict)   # info niedostępne dla graczy (tylko dla GM)
    world_state: str = ""            # bieżący opis sytuacji w świecie

    def next_turn(self) -> None:
        """Przechodzi do następnej tury."""
        self.current_turn += 1

    def adjust_difficulty(self, delta: float) -> None:
        """Dynamicznie dostosowuje poziom trudności (w przedziale 0,5–2,0)."""
        self.difficulty = round(max(MIN_DIFFICULTY, min(MAX_DIFFICULTY, self.difficulty + delta)), 2)

    def add_npc(self, npc: "NpcState | dict") -> NpcState:
        """Dodaje NPC do świata (słownik z polami NpcState jest konwertowany)."""
        if isinstance(npc, dict):
            npc = NpcState(**npc)
        self.active_npcs.append(npc)
        return npc

    def remove_npc(self, npc_name: str) -> None:
        """Usuwa NPC ze świata."""
        self.active_npcs = [n for n in self.active_npcs if n.name != npc_name]

    def alive_enemies(self) -> list[NpcState]:
        """Wrogowie, którzy nadal stoją na nogach."""
        return [n for n in self.active_npcs if n.hostile and n.active]

    def set_hidden_info(self, key: str, value: str) -> None:
        """Zapisuje informację niedostępną dla graczy."""
        self.hidden_info[key] = value

    def describe_state(self) -> str:
        """Zwięzły opis stanu dla promptów (autorytatywny: liczony w kodzie, nie przez LLM).

        Obok liczb jest słowny opis kondycji - małe modele nie wiedzą, co znaczy "HP 62/100",
        i bez niego opisują lekko rannych bohaterów jako leżących bez przytomności.
        """
        players = "; ".join(
            f"{p.name}: HP {p.hp}/100 ({player_condition(p.hp, p.active)}), "
            f"ekwipunek: {', '.join(p.inventory) or 'pusty'}"
            for p in self.players
        )
        enemies = "; ".join(
            f"{n.name}: HP {n.hp}/{n.max_hp} ({enemy_condition(n.hp, n.max_hp)})" for n in self.alive_enemies()
        )
        enemies_text = f"; wrogowie: {enemies}" if enemies else "; wrogów w pobliżu: brak"
        return f"Tura {self.current_turn}; gracze: {players}{enemies_text}"

    def get_public_state(self) -> dict:
        """Zwraca stan gry widoczny dla graczy (bez ukrytych informacji)."""
        return {
            "scenario": self.scenario,
            "vibe": self.vibe,
            "turn": self.current_turn,
            "difficulty": self.difficulty,
            "world_state": self.world_state,
            "active_npcs": [n.name for n in self.active_npcs if n.active],
            "players": [
                {"name": p.name, "hp": p.hp, "active": p.active}
                for p in self.players
            ],
        }
