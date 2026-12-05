import random

from src.rags.lore_rag import LoreRAG
from src.rags.npc_rag import NpcRAG
from src.rags.judge_rag import JudgeRAG
from src.rags.combat_rag import CombatRAG
from src.rags.chronicle_rag import ChronicleRAG
from src.agents.game_master_agent import GameMasterAgent
from src.agents.player_agent import PlayerAgent
from src.game_state.combat import (
    ActionIntent,
    Resolution,
    difficulty_delta,
    extract_declared_action,
    resolve_enemy_turn,
    resolve_player_action,
)
from src.game_state.game_state import GameState, GameVibe, ConversationMode, PlayerState
from src.game_state.mechanics import create_enemies
from src.game_state.scenario import VIBE_SETTINGS, Scenario, load_scenario, load_vibe_profile
from src.game_state.state_updater import apply_state_update
from src.image_gen import ImageGenConfig, IllustrationPipeline
from .metrics import SessionMetrics

# Po tylu rundach turowych bez wrogów GM wraca do rozmowy swobodnej (inaczej tryb turowy trwałby do końca sesji).
TURN_ROUNDS_BEFORE_FREE = 3
# Starcie trwa, dopóki są wrogowie, ale nie dłużej niż tyle rund (potem wrogowie się wycofują).
MAX_ENCOUNTER_ROUNDS = 8
# Powyżej tylu wpisów dziennik jest kompresowany przez Kronikarza.
JOURNAL_COMPRESS_THRESHOLD = 40
# Tyle znaków historii (całych wiadomości) widzi gracz AI.
PLAYER_CONTEXT_CHARS = 1200

# Persony graczy wraz ze statystykami walki (skala HP 100) i wyposażeniem startowym.
PLAYER_PRESETS = [
    {
        "persona": {
            "name": "Arin",
            "class": "złodziej",
            "traits": "przebiegły, skryty, nie ufa obcym",
            "backstory": "Wychował się na ulicach wielkiego miasta",
        },
        "ac": 13, "attack_bonus": 3, "damage_bonus": 4,
        "inventory": ["sztylet", "pochodnia", "prowiant", "mikstura leczenia"],
    },
    {
        "persona": {
            "name": "Theron",
            "class": "wojownik",
            "traits": "odważny, honorowy, lojalny",
            "backstory": "Były żołnierz Zakonu Srebrnego Ostrza",
        },
        "ac": 15, "attack_bonus": 4, "damage_bonus": 6,
        "inventory": ["miecz długi", "pochodnia", "prowiant", "mikstura leczenia"],
    },
]


class GameOrchestrator:
    """
    Orkiestrator rozgrywki – główny kontroler sesji RPG.
    Odpowiada za:
    - Przetwarzanie akcji graczy i mistrza gry (mechanika walki i testów liczona w kodzie).
    - Zarządzanie stanem świata, starciami, turami i trudnością.
    - Kierowanie zapytań do odpowiednich RAGów.
    - Wspólną szynę komunikacyjną między uczestnikami.
    """

    def __init__(self, llm, embed_model, vibe: str = "zrównoważona", scenario: "str | Scenario | None" = None,
                 num_players: int = 2, image_config: ImageGenConfig | None = None, gm_llm=None,
                 player_llms: list | None = None, new_session: bool = True, seed: int | None = None):
        self.llm = llm
        if new_session:
            ChronicleRAG.start_session()
        self.lore_rag = LoreRAG(llm=llm, embed_model=embed_model)
        self.npc_rag = NpcRAG(llm=llm, embed_model=embed_model)
        self.judge_rag = JudgeRAG(llm=llm, embed_model=embed_model)
        self.combat_rag = CombatRAG(llm=llm, embed_model=embed_model)
        self.chronicle_rag = ChronicleRAG(llm=llm, embed_model=embed_model)

        self.vibe = GameVibe(vibe)
        self.scenario = scenario if isinstance(scenario, Scenario) else load_scenario(scenario or None)
        self.rng = random.Random(seed)
        self.metrics = SessionMetrics()
        self.game_master = GameMasterAgent(llm=gm_llm or llm, vibe=vibe, vibe_profile=load_vibe_profile(self.vibe))
        self.game_state = GameState(
            scenario=self.scenario.name,
            vibe=self.vibe,
            difficulty=VIBE_SETTINGS[self.vibe].start_difficulty,
        )
        if self.scenario.gm_notes:
            self.game_state.set_hidden_info("wskazówki GM", self.scenario.gm_notes)
        self._pending_encounters = list(self.scenario.encounters)
        self._encounters_resolved = 0
        self._encounter_rounds = 0

        # MODUŁ 1: Gracze AI
        self.players: list[PlayerAgent] = []
        self._initialize_players(llm, num_players, player_llms)

        # MODUŁ 2: Wspólna szyna komunikacyjna (Message Bus)
        self.message_history: list[dict] = []

        # Indeks aktywnego gracza (dla TURN_BASED)
        self.active_player_index = 0

        # Przełączanie trybów: licznik rund turowych i początek bieżącej rozmowy swobodnej w historii
        self._turn_rounds = 0
        self._free_conv_start = 0
        self.last_state_changes: dict[str, list[str]] = {}
        self.last_resolution: Resolution | None = None
        self.action_log: list[dict] = []   # akcje graczy z wynikiem mechaniki i narracją GM (do metryk)

        # MODUŁ 6: Ilustracje (modele dyfuzyjne) – opcjonalne
        self.illustrator: IllustrationPipeline | None = (
            IllustrationPipeline(llm, image_config) if image_config and image_config.enabled else None
        )

    # ------------------------------------------------------------------
    # MODUŁ 1: Inicjalizacja graczy AI
    # ------------------------------------------------------------------

    def _initialize_players(self, llm, num_players: int, player_llms: list | None = None):
        """Tworzy graczy AI z predefiniowanymi personami (opcjonalnie z osobnym modelem dla każdego)."""
        for i, preset in enumerate(PLAYER_PRESETS[:max(0, num_players)]):
            persona = preset["persona"]
            agent_llm = player_llms[i] if player_llms and i < len(player_llms) and player_llms[i] else llm
            self.players.append(PlayerAgent(agent_llm, persona))
            self.game_state.players.append(PlayerState(
                name=persona["name"],
                persona=persona,
                hp=100,
                inventory=list(preset["inventory"]),
                active=True,
                ac=preset["ac"],
                attack_bonus=preset["attack_bonus"],
                damage_bonus=preset["damage_bonus"],
            ))

    # ------------------------------------------------------------------
    # Akcje gracza
    # ------------------------------------------------------------------

    def _secret_notes(self) -> str:
        return "; ".join(str(v) for v in self.game_state.hidden_info.values())

    def process_player_action(self, action: str, player_name: str) -> str:
        """
        Przetwarza akcję gracza:
        1. GM-LLM klasyfikuje akcję (atak, obrona, przedmiot, ucieczka, sprawdzenie).
        2. Kod rozstrzyga ją: rzuty k20, obrażenia, ekwipunek, zakaz walki między graczami.
        3. Mistrz Gry opisuje wynik (wynik mechaniki jest dla niego wiążący).
        4. Przedmioty (a poza starciem także HP) ustala arbiter; w starciu HP liczy wyłącznie kod.
        5. Zdarzenie i skutki trafiają do Kronikarza.
        """
        player_state = next((p for p in self.game_state.players if p.name == player_name), None)
        self.metrics.player_actions += 1

        resolution = Resolution()
        if player_state is not None:
            # Gdy gracz zadeklarował akcję w linii "AKCJA:", klasyfikujemy tylko ją (opis bywa wieloznaczny).
            declared = extract_declared_action(action) or action
            intent = self.game_master.interpret_action(declared, player_state, self.game_state)
            resolution = resolve_player_action(player_state, intent, self.game_state, self.rng, action_text=declared)
        self.last_resolution = resolution
        self._record_resolution(resolution)

        mechanics = "\n".join(resolution.lines)
        rules_context = self.judge_rag.query(f"Czy ta akcja jest zgodna z zasadami: {action}")
        response = self.game_master.react_to_player_action(
            action,
            self.game_state.describe_state(),
            player_name=player_name,
            persona=player_state.persona if player_state else None,
            rules=rules_context[:600],
            mechanics=mechanics,
            secret_notes=self._secret_notes(),
        )
        self.chronicle_rag.add_entry(f"[Tura {self.game_state.current_turn}] {player_name}: {action}")
        if mechanics:
            self.chronicle_rag.add_entry(f"[Tura {self.game_state.current_turn}] Mechanika: {mechanics}")
        self.chronicle_rag.add_entry(f"[GM]: {response}")

        self.action_log.append({
            "turn": self.game_state.current_turn,
            "player": player_name,
            "action": action,
            "kind": resolution.kind,
            "attacks": resolution.attacks,
            "hits": resolution.hits,
            "narration": response,
        })

        self.last_state_changes = {}
        hp_from_code = bool(resolution.lines) or bool(self.game_state.alive_enemies())
        updates = self.game_master.extract_state_updates(
            response, [p for p in self.game_state.players if p.active]
        )
        for state in self.game_state.players:
            update = updates.get(state.name)
            if update is None:
                continue
            if hp_from_code:
                update.hp_change = 0
                update.incapacitated = False
            changes = apply_state_update(state, update)
            if changes:
                self.last_state_changes[state.name] = changes
                self.chronicle_rag.add_entry(
                    f"[Tura {self.game_state.current_turn}] Stan {state.name}: {', '.join(changes)}"
                )
        return response

    def _record_resolution(self, resolution: Resolution) -> None:
        self.metrics.attacks += resolution.attacks
        self.metrics.hits += resolution.hits
        self.metrics.pvp_blocked += int(resolution.pvp_blocked)
        self.metrics.invalid_item_uses += int(resolution.invalid_item)
        self.metrics.enemies_defeated += len(resolution.defeated)

    def describe_situation(self, extra_context: str = "") -> str:
        """Mistrz Gry opisuje aktualną sytuację graczom."""
        state_summary = str(self.game_state.get_public_state())
        lore_context = self.lore_rag.query(self.game_state.world_state or "świat gry")
        full_context = f"{state_summary}\n{lore_context}\n{extra_context}"
        return self.game_master.narrate(self.game_state.world_state, full_context, self._secret_notes())

    # ------------------------------------------------------------------
    # Akcje mistrza gry i starcia
    # ------------------------------------------------------------------

    def add_npc(self, name: str, description: str, hostile: bool = False) -> None:
        """Orkiestracja NPC – dodaje postać do świata (domyślnie neutralną)."""
        self.game_state.add_npc({"name": name, "description": description, "hostile": hostile})

    def remove_npc(self, name: str) -> None:
        """Usuwa NPC ze świata."""
        self.game_state.remove_npc(name)

    def next_turn(self) -> int:
        """Przechodzi do następnej tury."""
        self.game_state.next_turn()
        return self.game_state.current_turn

    def adjust_difficulty(self, delta: float) -> float:
        """Dynamicznie dostosowuje poziom trudności."""
        self.game_state.adjust_difficulty(delta)
        return self.game_state.difficulty

    def _start_encounter(self) -> None:
        """Wprowadza do sceny kolejną grupę wrogów ze scenariusza (liczność zależy od stylu rozgrywki)."""
        if not self._pending_encounters:
            return
        key, base_count = self._pending_encounters.pop(0)
        settings = VIBE_SETTINGS[self.vibe]
        if self.vibe == GameVibe.CHAOTIC:
            count = self.rng.randint(settings.min_enemies, settings.max_enemies)
        else:
            count = max(settings.min_enemies, min(settings.max_enemies, base_count))
        self.game_state.active_npcs = [n for n in self.game_state.active_npcs if n.active]
        enemies = create_enemies(key, count, self.game_state.difficulty)
        for enemy in enemies:
            self.game_state.add_npc(enemy)
        self._encounter_rounds = 0
        self.metrics.encounters_started += 1
        text = "Na scenę wkraczają wrogowie: " + ", ".join(f"{e.name} (HP {e.hp})" for e in enemies) + "."
        print(f"[System] {text}\n")
        self.broadcast_message({
            "turn": self.game_state.current_turn,
            "speaker": "System",
            "type": "system",
            "content": text,
            "visible_to": ["all"],
        })
        self.chronicle_rag.add_entry(f"[Tura {self.game_state.current_turn}] {text}")

    def _enemy_phase(self) -> None:
        """Wrogowie atakują graczy (rzuty w kodzie); GM opisuje przebieg kontrataku."""
        resolution = resolve_enemy_turn(self.game_state, self.rng)
        self.metrics.enemy_attacks += resolution.attacks
        self.metrics.enemy_hits += resolution.hits
        if not resolution.lines:
            return
        mechanics = "\n".join(resolution.lines)
        print(f"[Mechanika]\n{mechanics}\n")
        narration = self.game_master.narrate_enemy_phase(mechanics, self.game_state.describe_state())
        print(f"GM: {narration}\n")
        self.chronicle_rag.add_entry(f"[Tura {self.game_state.current_turn}] Mechanika wrogów: {mechanics}")
        self.chronicle_rag.add_entry(f"[GM]: {narration}")
        self.broadcast_message({
            "turn": self.game_state.current_turn,
            "speaker": "GM",
            "type": "narration",
            "content": narration,
            "visible_to": ["all"],
        })

    def _end_encounter(self, won: bool) -> None:
        """Kończy starcie: dostosowuje trudność i wraca do rozmowy swobodnej."""
        self._encounters_resolved += 1
        if won:
            self.metrics.encounters_won += 1
        old = self.game_state.difficulty
        self.game_state.adjust_difficulty(difficulty_delta(self.game_state))
        self.metrics.difficulty_history.append(self.game_state.difficulty)
        outcome = "wrogowie pokonani" if won else "wrogowie się wycofują"
        print(f"\n[GM kończy starcie: {outcome}; trudność {old} -> {self.game_state.difficulty}]\n")
        self.game_state.active_npcs = []
        self.game_state.conversation_mode = ConversationMode.FREE
        self._free_conv_start = len(self.message_history)
        self._turn_rounds = 0
        self._encounter_rounds = 0

    # ------------------------------------------------------------------
    # RAG query routing
    # ------------------------------------------------------------------

    def query(self, question: str, context: str = "auto") -> str:
        """
        Wysyła zapytanie do odpowiedniego RAG na podstawie kontekstu.

        Args:
            question: Pytanie gracza lub zdarzenie w grze.
            context: 'lore' | 'npc' | 'rules' | 'combat' | 'chronicle' | 'auto'
        """
        if context == "auto":
            context = self._detect_context(question)

        if context == "lore":
            return self.lore_rag.query(question)
        elif context == "npc":
            return self.npc_rag.query(question)
        elif context == "rules":
            return self.judge_rag.query(question)
        elif context == "combat":
            return self.combat_rag.query(question)
        elif context == "chronicle":
            return self.chronicle_rag.query(question)
        else:
            return "Nieznany kontekst. Użyj: 'lore', 'npc', 'rules', 'combat' lub 'chronicle'."

    def _detect_context(self, question: str) -> str:
        """Heurystyka do wykrywania kontekstu na podstawie słów kluczowych."""
        question_lower = question.lower()
        combat_keywords = ["obrażenia", "obrażeń", "bestiariusz", "wróg", "wrogowie", "goblin", "wilk", "szkielet"]
        rules_keywords = ["zasada", "walka", "atak", "combat", "bitwa", "obrona", "hp", "dmg", "rzut", "kostka"]
        npc_keywords = ["postać", "npc", "rozmowa", "dialog", "kupiec", "strażnik"]
        chronicle_keywords = ["historia", "poprzednio", "pamiętasz", "było", "wydarzyło", "przeszłość"]

        if any(kw in question_lower for kw in chronicle_keywords):
            return "chronicle"
        elif any(kw in question_lower for kw in combat_keywords):
            return "combat"
        elif any(kw in question_lower for kw in rules_keywords):
            return "rules"
        elif any(kw in question_lower for kw in npc_keywords):
            return "npc"
        else:
            return "lore"

    # ------------------------------------------------------------------
    # MODUŁ 2: Message Bus - Wspólna szyna komunikacyjna
    # ------------------------------------------------------------------

    def broadcast_message(self, message: dict):
        """Dodaje wiadomość do wspólnej szyny komunikacyjnej i (opcjonalnie) zleca ilustrację sceny."""
        self.message_history.append(message)
        self._maybe_illustrate(message)

    def _safe_lore_query(self, text: str) -> str:
        try:
            return self.lore_rag.query(text)
        except Exception:
            return ""

    def _maybe_illustrate(self, message: dict) -> None:
        if self.illustrator is None or message.get("type") != "narration":
            return
        events = [f"{m['speaker']}: {m['content']}" for m in self.message_history[-4:]]
        # Zapytanie RAG wykona się dopiero, gdy scena przejdzie tanie filtry (limit obrazów, odstęp tur).
        self.illustrator.on_event(message, self.game_state, events, lambda: self._safe_lore_query(message["content"][:300]))

    def finish_illustrations(self):
        """Kończy sesję ilustracji (render zaległych scen, galeria HTML). Zwraca ścieżkę galerii lub None."""
        return self.illustrator.close() if self.illustrator else None

    def get_visible_history(self, player_name: str, max_chars: int | None = None) -> str:
        """
        Zwraca historię wiadomości widoczną dla gracza (prywatne wiadomości trafiają tylko do adresata).
        Z `max_chars` zwraca najnowsze wiadomości w całości (bez ucinania w środku), mieszczące się w budżecie.
        """
        lines = [
            f"{msg['speaker']}: {msg['content']}"
            for msg in self.message_history
            if "all" in msg.get("visible_to", []) or player_name in msg.get("visible_to", [])
        ]
        if max_chars is None:
            return "\n".join(lines[-10:])  # ostatnie 10 wiadomości

        picked: list[str] = []
        used = 0
        for line in reversed(lines):
            if used + len(line) > max_chars:
                if not picked:
                    picked.append(self._cut_at_sentence(line, max_chars))
                break
            picked.append(line)
            used += len(line) + 1
        return "\n".join(reversed(picked))

    @staticmethod
    def _cut_at_sentence(text: str, limit: int) -> str:
        """Skraca zbyt długą wiadomość do ostatniego pełnego zdania mieszczącego się w limicie."""
        if len(text) <= limit:
            return text
        head = text[:limit]
        end = max(head.rfind("."), head.rfind("!"), head.rfind("?"))
        return head[: end + 1] if end > limit // 2 else head

    def _situation_for(self, player_name: str, default: str) -> str:
        """Kontekst dla gracza AI: streszczenie kroniki (jeśli jest) i ostatnie wiadomości w całości."""
        history = self.get_visible_history(player_name, max_chars=PLAYER_CONTEXT_CHARS) or default
        summary = self.chronicle_rag.latest_summary()
        return f"Dotychczasowa fabuła: {summary}\n\n{history}" if summary else history

    # ------------------------------------------------------------------
    # MODUŁ 3: Tryby konwersacji
    # ------------------------------------------------------------------

    def start_adventure(self) -> str:
        """GM rozpoczyna przygodę zgodnie z wybranym scenariuszem."""
        intro_context = self.lore_rag.query(self.scenario.location or self.scenario.name)
        intro = self.game_master.narrate(
            situation=self.scenario.intro or f"Początek przygody: {self.scenario.name}",
            context=intro_context,
            secret_notes=self._secret_notes(),
        )
        self.broadcast_message({
            "turn": 0,
            "speaker": "GM",
            "type": "narration",
            "content": intro,
            "visible_to": ["all"]
        })
        return intro

    def run_free_conversation(self, max_exchanges: int = 3):
        """Rozmowa swobodna - gracze AI rozmawiają między sobą."""
        for i in range(max_exchanges):
            # Każdy gracz po kolei (ale bez sztywnej tury bojowej)
            for player_agent in self.players:
                player_name = player_agent.persona["name"]

                # Gracz widzi co mówili inni (całe wiadomości + streszczenie kroniki)
                situation = self._situation_for(player_name, "Rozpoczynacie przygodę...")

                # Gracz AI decyduje co powiedzieć/zrobić
                action = player_agent.decide_action(situation=situation, available_actions=None)

                print(f"{player_name}: {action}\n")

                # Broadcast do wszystkich
                self.broadcast_message({
                    "turn": self.game_state.current_turn,
                    "speaker": player_name,
                    "type": "dialog",
                    "content": action,
                    "visible_to": ["all"]
                })

                # Zapisz w kronice
                self.chronicle_rag.add_entry(
                    f"[Tura {self.game_state.current_turn}] {player_name}: {action}"
                )

            # GM sprawdza czy zakończyć rozmowę (oceniamy tylko wiadomości z bieżącej rozmowy swobodnej)
            if self.game_master.should_end_free_conversation(self.message_history[self._free_conv_start:]):
                print("\n[GM kończy rozmowę swobodną]\n")
                self.game_state.conversation_mode = ConversationMode.TURN_BASED
                self._turn_rounds = 0
                self._start_encounter()
                break

        self.game_state.next_turn()
        self._maybe_compress_journal()

    def _player_status(self, player_state: PlayerState) -> str:
        status = f"Twój stan: HP {player_state.hp}/100, ekwipunek: {', '.join(player_state.inventory) or 'pusty'}."
        allies = [p.name for p in self.game_state.players if p is not player_state]
        if allies:
            status += f" Twoi sojusznicy (nie wolno ich atakować): {', '.join(allies)}."
        enemies = self.game_state.alive_enemies()
        if enemies:
            status += " Wrogowie: " + ", ".join(f"{e.name} (HP {e.hp}/{e.max_hp})" for e in enemies) + "."
        return status

    def _maybe_compress_journal(self) -> None:
        """Kronikarz podsumowuje starsze wpisy, gdy dziennik robi się zbyt długi."""
        if self.chronicle_rag.entry_count() > JOURNAL_COMPRESS_THRESHOLD:
            self.chronicle_rag.compress_journal()

    def run_turn_based_round(self):
        """Jedna runda turowa - każdy gracz po kolei, potem wrogowie."""
        self.metrics.rounds += 1
        for player_state in self.game_state.players:
            if not player_state.active:
                print(f"[{player_state.name} jest nieprzytomny]\n")
                continue
            if self._encounter_started() and not self.game_state.alive_enemies():
                break  # wrogowie już pokonani - pozostali gracze nie muszą atakować pustego pola

            # Znajdź odpowiadającego PlayerAgent
            player_agent = next(
                (p for p in self.players if p.persona["name"] == player_state.name),
                None
            )

            if not player_agent:
                continue

            # Gracz AI podejmuje decyzję (zna swój stan i wrogów; status na końcu, żeby nie został ucięty)
            situation = self._situation_for(player_state.name, "Jesteś w walce...")
            action = player_agent.decide_action(
                situation=f"{situation}\n\n{self._player_status(player_state)}",
                available_actions=["Atak (wskaż wroga po imieniu)", "Obrona", "Użyj przedmiotu z ekwipunku", "Uciekaj"]
            )

            print(f"\n{player_state.name}: {action}")

            # GM przetwarza akcję (mechanika w kodzie, potem narracja)
            result = self.process_player_action(action, player_state.name)
            if self.last_resolution and self.last_resolution.lines:
                print("[Mechanika] " + "\n[Mechanika] ".join(self.last_resolution.lines))
            print(f"GM: {result}\n")
            for name, changes in self.last_state_changes.items():
                print(f"[Stan] {name}: {', '.join(changes)}")
            if self.last_state_changes:
                print()

            # Broadcast: najpierw akcja gracza, potem narracja GM (to ona jest ilustrowana)
            self.broadcast_message({
                "turn": self.game_state.current_turn,
                "speaker": player_state.name,
                "type": "action",
                "content": action,
                "visible_to": ["all"]
            })
            self.broadcast_message({
                "turn": self.game_state.current_turn,
                "speaker": "GM",
                "type": "narration",
                "content": result,
                "visible_to": ["all"]
            })

        if self.game_state.alive_enemies():
            self._enemy_phase()

        # Następna tura
        self.game_state.next_turn()
        self._maybe_compress_journal()
        self._turn_rounds += 1
        self._encounter_rounds += 1
        self._maybe_leave_turn_based()

    def _encounter_started(self) -> bool:
        return any(n.hostile for n in self.game_state.active_npcs)

    def _maybe_leave_turn_based(self) -> None:
        """Koniec starcia (wrogowie pokonani albo wycofani) lub, bez wrogów, powrót do rozmowy po kilku rundach."""
        if self.is_game_over():
            return
        if self._encounter_started():
            if not self.game_state.alive_enemies():
                self._end_encounter(won=True)
            elif self._encounter_rounds >= MAX_ENCOUNTER_ROUNDS:
                self._end_encounter(won=False)
        elif self._turn_rounds >= TURN_ROUNDS_BEFORE_FREE:
            print("\n[GM kończy scenę - wrócicie do swobodnej rozmowy]\n")
            self.game_state.conversation_mode = ConversationMode.FREE
            self._free_conv_start = len(self.message_history)
            self._turn_rounds = 0

    def display_game_state(self):
        """Wyświetla aktualny stan gry."""
        print("\n--- STAN GRY ---")
        for player in self.game_state.players:
            status = "✅" if player.active else "❌"
            print(f"{status} {player.name}: HP {player.hp}/100, Ekwipunek: {len(player.inventory)} przedmiotów")
        for enemy in self.game_state.alive_enemies():
            print(f"👹 {enemy.name}: HP {enemy.hp}/{enemy.max_hp}")
        print(f"Tura: {self.game_state.current_turn}")
        print(f"Trudność: {self.game_state.difficulty}")
        print(f"Tryb: {self.game_state.conversation_mode}")
        print("-----------------\n")

    def run_session(self, max_turns: int = 10, free_exchanges: int = 2) -> str:
        """Prowadzi grę do końca (porażka, zwycięstwo albo limit tur). Zwraca wynik: victory | defeat | limit."""
        for _ in range(max_turns):
            self.display_game_state()
            if self.is_finished():
                break

            if self.game_state.conversation_mode == ConversationMode.FREE:
                print("\n--- ROZMOWA SWOBODNA ---\n")
                self.run_free_conversation(max_exchanges=free_exchanges)
            else:
                print("\n--- TRYB TUROWY ---\n")
                self.run_turn_based_round()

            print("\n" + "-" * 60 + "\n")
        return self.outcome()

    def is_game_over(self) -> bool:
        """Sprawdza czy gra się skończyła porażką (wszyscy gracze nieprzytomni)."""
        return bool(self.game_state.players) and all(not player.active for player in self.game_state.players)

    def is_victory(self) -> bool:
        """Zwycięstwo: wszystkie starcia ze scenariusza rozstrzygnięte, a gracze żyją."""
        total = len(self.scenario.encounters)
        return (
            total > 0
            and self._encounters_resolved >= total
            and not self.game_state.alive_enemies()
            and not self.is_game_over()
        )

    def is_finished(self) -> bool:
        return self.is_game_over() or self.is_victory()

    def outcome(self) -> str:
        if self.is_game_over():
            return "defeat"
        return "victory" if self.is_victory() else "limit"

    def get_ending(self) -> str:
        """Zwraca zakończenie gry."""
        outcome = self.outcome()
        if outcome == "defeat":
            return "Wszyscy gracze polegli. Przygoda zakończona porażką."
        if outcome == "victory":
            return "Wszystkie zagrożenia pokonane. Przygoda zakończona sukcesem!"
        return "Limit tur wyczerpany - przygoda pozostała nieukończona."
