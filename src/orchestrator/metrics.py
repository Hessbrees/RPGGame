from dataclasses import asdict, dataclass, field


@dataclass
class SessionMetrics:
    """Liczniki z jednej sesji; służą do porównania modeli w eksperymencie (scripts/run_game_experiments.py)."""

    rounds: int = 0
    player_actions: int = 0
    attacks: int = 0
    hits: int = 0
    enemy_attacks: int = 0
    enemy_hits: int = 0
    pvp_blocked: int = 0
    invalid_item_uses: int = 0
    encounters_started: int = 0
    encounters_won: int = 0
    enemies_defeated: int = 0
    npcs_met: int = 0
    difficulty_history: list[float] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)
