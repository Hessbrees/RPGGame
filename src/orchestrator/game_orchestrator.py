import random
import re

from src.rags.lore_rag import LoreRAG
from src.rags.npc_rag import NpcRAG
from src.rags.judge_rag import JudgeRAG
from src.rags.combat_rag import CombatRAG
from src.rags.chronicle_rag import ChronicleRAG
from src.agents.game_master_agent import GameMasterAgent
from src.agents.player_agent import PlayerAgent, action_body as extract_spoken
from src.game_state.combat import (
    ActionIntent,
    Resolution,
    difficulty_delta,
    extract_declared_action,
    free_deed_intent,
    resolve_enemy_turn,
    resolve_player_action,
)
from src.game_state.game_state import GameState, GameVibe, ConversationMode, NpcState, PlayerState
from src.game_state.mechanics import ENEMY_ATTACKS, ENEMY_TEMPLATES, create_enemies
from src.game_state.npcs import NpcProfile, find_profile, load_npc_profiles
from src.game_state.party import select_party
from src.game_state.scenario import VIBE_SETTINGS, Scenario, load_scenario, load_vibe_profile, visible_gm_notes
from src.game_state.state_updater import MAX_HP as MAX_PLAYER_HP, apply_state_update
from src.image_gen import ImageGenConfig, IllustrationPipeline
from src.session import SessionLog
from .metrics import SessionMetrics

# Po tylu rundach turowych bez wrogów GM wraca do rozmowy swobodnej (inaczej tryb turowy trwałby do końca sesji).
TURN_ROUNDS_BEFORE_FREE = 3
# Po tylu rundach starcia wrogowie, którzy przegrywają, wycofują się. Ci, którzy wygrywają, walczą dalej:
# wcześniej troll z 34/78 HP "uciekał" od jednej rannej łuczniczki i gra liczyła to jako zwycięstwo.
MAX_ENCOUNTER_ROUNDS = 8
# Powyżej tylu wpisów dziennik jest kompresowany przez Kronikarza.
JOURNAL_COMPRESS_THRESHOLD = 40
# Tyle znaków historii (całych wiadomości) widzi gracz AI.
PLAYER_CONTEXT_CHARS = 1200
# Tyle znaków historii widzi Mistrz Gry odpowiadający w rozmowie swobodnej.
GM_CONTEXT_CHARS = 1500
# Rozmowa swobodna: GM odpowiada drużynie co najmniej tyle razy, zanim zgodzi się na starcie,
# a po tylu odpowiedziach zagrożenie nadchodzi samo (tempo jak przy stole).
MIN_FREE_BEATS = 2
MAX_FREE_BEATS = 3
# Spodziewana liczba tur na jedno starcie razem z rozmową przed nim (do rozkładu ilustracji).
TURNS_PER_ENCOUNTER = 10
# Napotkana postać niezależna odpowiada drużynie tyle razy, potem odchodzi (albo wcześniej, gdy zaczyna się walka).
NPC_MAX_REPLIES = 2
# Tyle znaków historii widzi model grający NPC.
NPC_CONTEXT_CHARS = 800
# Oferta za informację od NPC (zapłata, przysługa) - wtedy postać może zdradzić, co wie.
NPC_OFFER = re.compile(r"\b(złot\w*|monet\w*|zapłac\w*|płac\w*|nagrod\w*|przysług\w*|sakiewk\w*|dam ci|dostaniesz|"
                       r"chleb\w*|jedzeni\w*|prowiant\w*)", re.IGNORECASE)
# Tyle ostatnich kwestii drużyny gracz ma nie powtarzać (także cudzych).
PARTY_LINES_KEPT = 6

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
                 player_llms: list | None = None, new_session: bool = True, seed: int | None = None,
                 party: list[dict] | None = None,
                 log: SessionLog | None = None):
        self.llm = llm
        # Wszystko, co widać w terminalu i w raporcie sesji, przechodzi przez SessionLog.
        self.log = log or SessionLog()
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
        self._aftermath = ""   # jak skończyło się ostatnie starcie (dla GM w rozmowie swobodnej)
        # Postacie niezależne ze scenariusza: (po ilu starciach się pojawia, profil z data/npcs).
        profiles = load_npc_profiles()
        self._pending_npcs: list[tuple[int, NpcProfile]] = [
            (after, find_profile(name, profiles)) for after, name in self.scenario.npcs
        ]
        self.present_npc: NpcProfile | None = None
        self._npc_replies = 0
        self._gone_npcs: list[str] = []   # NPC, którzy już odeszli (gracze i GM przywracali ich do sceny)
        self._party_lines: list[str] = []   # ostatnie kwestie całej drużyny (gracze kopiowali się nawzajem)
        self._seed = seed

        # MODUŁ 1: Gracze AI
        self.players: list[PlayerAgent] = []
        self._initialize_players(llm, num_players, player_llms, party)
        self.game_master.set_party(self._party_description())
        self.log.update_meta(
            scenario=self.scenario.name,
            vibe=self.vibe.value,
            seed=seed,
            players=[{"name": p.name, **{k: v for k, v in p.persona.items() if k in ("class", "traits")}}
                     for p in self.game_state.players],
        )

        # MODUŁ 2: Wspólna szyna komunikacyjna (Message Bus)
        self.message_history: list[dict] = []

        # Indeks aktywnego gracza (dla TURN_BASED)
        self.active_player_index = 0

        # Przełączanie trybów: licznik rund turowych i początek bieżącej rozmowy swobodnej w historii
        self._turn_rounds = 0
        self._free_conv_start = 0
        self._free_beats = 0   # odpowiedzi GM w bieżącej rozmowie swobodnej
        self.last_state_changes: dict[str, list[str]] = {}
        self.last_resolution: Resolution | None = None
        self.action_log: list[dict] = []   # akcje graczy z wynikiem mechaniki i narracją GM (do metryk)

        # MODUŁ 6: Ilustracje (modele dyfuzyjne) – opcjonalne
        if image_config and image_config.planned_turns > 0 and self.scenario.encounters:
            # Gra kończy się po ostatnim starciu (ok. 8-10 tur na starcie), więc przy dużym limicie tur
            # obrazy rozkładamy na spodziewaną długość sesji, a nie na sam limit.
            image_config.planned_turns = min(image_config.planned_turns,
                                             TURNS_PER_ENCOUNTER * len(self.scenario.encounters))
        self.illustrator: IllustrationPipeline | None = (
            IllustrationPipeline(llm, image_config, setting=self.scenario.visual)
            if image_config and image_config.enabled else None
        )

    # ------------------------------------------------------------------
    # MODUŁ 1: Inicjalizacja graczy AI
    # ------------------------------------------------------------------

    def _initialize_players(self, llm, num_players: int, player_llms: list | None = None,
                            party: list[dict] | None = None):
        """Tworzy graczy AI z predefiniowanymi personami (opcjonalnie z osobnym modelem dla każdego)."""
        presets = party if party is not None else select_party(num_players)
        names = [p["persona"]["name"] for p in presets]
        for i, preset in enumerate(presets):
            persona = preset["persona"]
            agent_llm = player_llms[i] if player_llms and i < len(player_llms) and player_llms[i] else llm
            companions = [n for n in names if n != persona["name"]]
            # Osobny generator na gracza (długość wypowiedzi), żeby nie przesuwać rzutów kośćmi w grze.
            rng = random.Random(None if self._seed is None else f"{self._seed}-{persona['name']}")
            self.players.append(PlayerAgent(agent_llm, persona, companions=companions, rng=rng))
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
        """
        Tajne notatki dla GM. Zdania o wrogach, których drużyna jeszcze nie spotkała, są ukryte - model
        wykładał cały plan scenariusza (troll przy kamieniu w pierwszej scenie, Widmo przed szkieletami).
        """
        unmet = [key for key, _ in self._pending_encounters]
        notes = []
        for key, value in self.game_state.hidden_info.items():
            notes.append(visible_gm_notes(str(value), unmet) if key == "wskazówki GM" else str(value))
        return "; ".join(n for n in notes if n)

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
        # Tajne notatki GM dostaje tylko w rozmowie swobodnej (w walce zdradzał je wprost).
        response = self.game_master.react_to_player_action(
            action,
            self.game_state.describe_state(),
            player_name=player_name,
            persona=player_state.persona if player_state else None,
            rules=rules_context[:600],
            mechanics=mechanics,
            enemies=self._enemy_labels(),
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
        # W starciu (i przy każdej akcji z mechaniką) HP i ekwipunek liczy wyłącznie kod. Arbiter-LLM
        # tworzył tam przedmioty z niczego ("zdobyto: sztylet", którego nikt nie miał), więc go nie pytamy.
        if resolution.lines or self.game_state.alive_enemies() or self._encounter_started():
            return response
        updates = self.game_master.extract_state_updates(
            response, [p for p in self.game_state.players if p.active]
        )
        for state in self.game_state.players:
            update = updates.get(state.name)
            if update is None:
                continue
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
        return self.game_master.narrate(self.game_state.world_state, full_context, self._secret_notes(),
                                        party=self._party_description())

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
        if self.present_npc is not None:
            self._npc_leaves(f"{self.present_npc.short_name} cofa się i znika, zanim dojdzie do walki.")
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
        self._aftermath = ""
        self.metrics.encounters_started += 1
        text = "Na scenę wkraczają wrogowie: " + ", ".join(f"{e.name} (HP {e.hp})" for e in enemies) + "."
        self._say("system", "System", text)
        self.chronicle_rag.add_entry(f"[Tura {self.game_state.current_turn}] {text}")
        # GM opisuje dokładnie tych wrogów, których wprowadził system (bez zmyślonych potworów i bez sekretów).
        with self.log.waiting("Mistrz Gry opisuje zagrożenie…"):
            arrival = self.game_master.narrate_encounter(
                [e.name for e in enemies], self.game_state.describe_state(), details=self._enemy_labels()
            )
        self._say("narration", "GM", arrival, illustrate_first=True)
        self.chronicle_rag.add_entry(f"[GM]: {arrival}")

    def _enemy_labels(self) -> list[str]:
        """Żywi wrogowie z opisem, czym walczą (dla narratora)."""
        return [f"{e.name} (walczy: {ENEMY_ATTACKS.get(e.kind, 'bronią')})" for e in self.game_state.alive_enemies()]

    def _enemy_phase(self) -> None:
        """Wrogowie atakują graczy (rzuty w kodzie); GM opisuje przebieg kontrataku."""
        resolution = resolve_enemy_turn(self.game_state, self.rng)
        self.metrics.enemy_attacks += resolution.attacks
        self.metrics.enemy_hits += resolution.hits
        if not resolution.lines:
            return
        mechanics = "\n".join(resolution.lines)
        self.log.emit("mechanics", speaker="Wrogowie", turn=self.game_state.current_turn, lines=resolution.lines)
        with self.log.waiting("Mistrz Gry opisuje kontratak…"):
            narration = self.game_master.narrate_enemy_phase(mechanics, self.game_state.describe_state(),
                                                             enemies=self._enemy_labels())
        self.chronicle_rag.add_entry(f"[Tura {self.game_state.current_turn}] Mechanika wrogów: {mechanics}")
        self.chronicle_rag.add_entry(f"[GM]: {narration}")
        self._say("narration", "GM", narration)

    def _end_encounter(self, won: bool) -> None:
        """Kończy starcie: dostosowuje trudność i wraca do rozmowy swobodnej."""
        self._encounters_resolved += 1
        if won:
            self.metrics.encounters_won += 1
        old = self.game_state.difficulty
        self.game_state.adjust_difficulty(difficulty_delta(self.game_state))
        self.metrics.difficulty_history.append(self.game_state.difficulty)
        outcome = "wrogowie pokonani" if won else "wrogowie się wycofują"
        self.log.emit("system", f"Koniec starcia: {outcome} (trudność {old} -> {self.game_state.difficulty})",
                      turn=self.game_state.current_turn, won=won)
        # Wynik starcia trafia na szynę (widzą go gracze i GM) - wcześniej po ucieczce wilka wszyscy
        # rozmawiali tak, jakby nadal stał obok.
        hostile = [n for n in self.game_state.active_npcs if n.hostile]
        fled = [n.name for n in hostile if n.active]
        fallen = [n.name for n in hostile if not n.active]
        parts = []
        if fallen:
            parts.append(f"Pokonani: {', '.join(fallen)} - leżą na ziemi i już nie wstaną.")
        if len(fled) == 1:
            parts.append(f"{fled[0]} ucieka i znika z pola widzenia - nie ma go już w pobliżu.")
        elif fled:
            parts.append(f"{', '.join(fled)} uciekają i znikają z pola widzenia - nie ma ich już w pobliżu.")
        self._aftermath = " ".join(parts) or "Walka dobiegła końca."
        self._say("system", "System", f"Po walce: {self._aftermath}")
        self.chronicle_rag.add_entry(f"[Tura {self.game_state.current_turn}] Po walce: {self._aftermath}")
        self.game_state.active_npcs = []
        self.game_state.conversation_mode = ConversationMode.FREE
        self._free_conv_start = len(self.message_history)
        self._free_beats = 0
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

    def _say(self, kind: str, speaker: str, content: str, illustrate_first: bool = False) -> None:
        """
        Pokazuje wypowiedź (terminal, raport sesji) i wysyła ją na wspólną szynę komunikacyjną.
        `illustrate_first` oznacza scenę, która dostaje ilustrację poza kolejnością (pojawienie się wrogów).
        """
        event_id = self.log.emit(kind, content, speaker=speaker, turn=self.game_state.current_turn)
        message = {
            "turn": self.game_state.current_turn,
            "speaker": speaker,
            "type": kind,
            "content": content,
            "visible_to": ["all"],
            "event_id": event_id,
        }
        if illustrate_first:
            message["priority"] = True
        self.broadcast_message(message)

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
        self.log.emit("header", turn=0, scenario=self.scenario.name, vibe=self.vibe.value,
                      players=[{"name": p.name, "class": p.persona.get("class", "")} for p in self.game_state.players],
                      **self._report_link())
        with self.log.waiting("Mistrz Gry przygotowuje scenę…"):
            intro_context = self.lore_rag.query(self.scenario.location or self.scenario.name)
            # Bez tajnych notatek: we wstępie modele wykładały je wprost (Widmo, kamień w korzeniach).
            intro = self.game_master.narrate(
                situation=self.scenario.intro or f"Początek przygody: {self.scenario.name}",
                context=intro_context[:1200],
                party=self._party_description(),
            )
        self._say("narration", "GM", intro)
        return intro

    def _party_description(self) -> str:
        return ", ".join(
            f"{p.name} ({', '.join(v for v in (p.persona.get('class', 'poszukiwacz przygód'), p.persona.get('gender')) if v)})"
            for p in self.game_state.players
        )

    def _report_link(self) -> dict:
        if not self.log.recorder:
            return {}
        path = self.log.recorder.report_path.resolve()
        return {"report": str(path), "report_uri": path.as_uri()}

    def run_free_conversation(self, max_exchanges: int = 2):
        """
        Rozmowa swobodna jak przy prawdziwym stole: każdy gracz mówi do drużyny, może coś zrobić
        (czynności niepewne rozstrzyga test k20) i zapytać Mistrza Gry, a po każdej rundzie GM odpowiada,
        wnosi nowy szczegół i decyduje, czy drużyna wchodzi w starcie.
        """
        for _ in range(max_exchanges):
            turn = self.game_state.current_turn
            self._maybe_meet_npc()
            history = self._gm_history()   # przed wypowiedziami tej rundy - te GM dostaje osobno
            table: list[str] = []
            mechanics: list[str] = []
            for player_agent in self.players:
                player_name = player_agent.persona["name"]
                player_state = next((p for p in self.game_state.players if p.name == player_name), None)
                if player_state is not None and not player_state.active:
                    continue
                situation = self._situation_for(player_name, "Rozpoczynacie przygodę...") + self._npc_hint()
                with self.log.waiting(f"{player_name} się zastanawia…"):
                    # Wypowiedzi towarzyszy z tej rundy - gracz ma ich nie powtarzać (ani kwestii z poprzednich
                    # rund) i nie zwracać się do NPC, którzy już odeszli.
                    free_turn = player_agent.take_free_turn(situation, others=[line[2:] for line in table],
                                                            recent=self._party_lines, absent=self._gone_npcs)
                self._remember_line(free_turn.speech)

                message = free_turn.as_message()
                event_id = self.log.emit("dialog", message, speaker=player_name, turn=turn,
                                         speech=free_turn.speech, deed=free_turn.deed, question=free_turn.question)
                self.broadcast_message({"turn": turn, "speaker": player_name, "type": "dialog", "content": message,
                                        "visible_to": ["all"], "event_id": event_id})
                self.chronicle_rag.add_entry(f"[Tura {turn}] {player_name}: {message}")
                table.append(f"- {player_name}: {message}")

                intent = free_deed_intent(free_turn.deed)
                if intent is not None and player_state is not None:
                    resolution = resolve_player_action(player_state, intent, self.game_state, self.rng,
                                                       action_text=free_turn.deed)
                    self._record_resolution(resolution)
                    # Test dotyczy czynności, więc w zapisie pokazujemy, co postać próbowała zrobić.
                    label = f"test ({self._short(free_turn.deed)})"
                    lines = [line.replace("sprawdzenie", label, 1) for line in resolution.lines]
                    self.log.emit("mechanics", speaker=player_name, turn=turn, lines=lines)
                    self.chronicle_rag.add_entry(f"[Tura {turn}] Mechanika: {' '.join(lines)}")
                    mechanics.extend(lines)

            if not table:
                break
            npc_label = ""
            if self.present_npc is not None:
                # NPC odpowiada drużynie własnym głosem, zanim odezwie się GM (GM widzi jego kwestię).
                npc_label = self.present_npc.label()
                # Wiedzę NPC zdradza dopiero za zapłatę lub przysługę albo po udanym teście drużyny.
                reveal = any("sukces" in line for line in mechanics) or bool(NPC_OFFER.search("\n".join(table)))
                npc_line = self._npc_says(table="\n".join(table), mechanics="\n".join(mechanics), reveal=reveal)
                table.append(f"- {self.present_npc.short_name} (postać niezależna): „{npc_line}”")
                self._npc_replies += 1
            self._free_beats += 1
            final_beat = self._free_beats >= MAX_FREE_BEATS and bool(self._pending_encounters)
            with self.log.waiting("Mistrz Gry odpowiada…"):
                reply, wants_combat = self.game_master.respond_to_table(
                    turns="\n".join(table),
                    history=history,
                    location=self.scenario.location or self.scenario.name,
                    goal=self.scenario.goal,
                    mechanics="\n".join(mechanics),
                    threat=self._next_threat(),
                    secret_notes=self._secret_notes(),
                    final_beat=final_beat,
                    aftermath=self._aftermath,
                    npc=npc_label,
                    gone=self._gone_npcs,
                )
            self._say("narration", "GM", reply)
            self.chronicle_rag.add_entry(f"[GM]: {reply}")
            if self.present_npc is not None and self._npc_replies >= NPC_MAX_REPLIES:
                self._npc_leaves(f"{self.present_npc.short_name} odchodzi swoją drogą.")

            # Starcie zaczyna się, gdy GM uzna, że drużyna weszła w zagrożenie (nie od razu po pierwszych słowach),
            # albo po kilku rundach rozmowy - tempo sesji pilnuje Mistrz Gry, a nie przypadkowe słowa graczy.
            ready = wants_combat and self._free_beats >= MIN_FREE_BEATS
            if self._pending_encounters and (ready or final_beat):
                reason = "drużyna wchodzi w zagrożenie" if ready else "zagrożenie nadchodzi"
                self.log.emit("system", f"Mistrz Gry kończy rozmowę swobodną – {reason}", turn=turn)
                self.game_state.conversation_mode = ConversationMode.TURN_BASED
                self._turn_rounds = 0
                self._start_encounter()
                break

        self.game_state.next_turn()
        self._maybe_compress_journal()

    # ------------------------------------------------------------------
    # Postacie niezależne (NPC)
    # ------------------------------------------------------------------

    def _maybe_meet_npc(self) -> None:
        """Gdy przyszła pora (po N rozstrzygniętych starciach, poza walką), na drodze drużyny staje kolejny NPC."""
        if (self.present_npc is not None or not self._pending_npcs or self.game_state.alive_enemies()
                or self._pending_npcs[0][0] > self._encounters_resolved):
            return
        _, npc = self._pending_npcs.pop(0)
        self.present_npc = npc
        self._npc_replies = 0
        self.game_state.add_npc(NpcState(name=npc.name, description=npc.role, hostile=False))
        self.metrics.npcs_met += 1
        self._say("system", "System", f"Na drodze drużyny staje: {npc.label()}.")
        self.chronicle_rag.add_entry(f"[Tura {self.game_state.current_turn}] Drużyna spotyka: {npc.label()}")
        self._npc_says(opening=True)

    def _npc_says(self, table: str = "", mechanics: str = "", opening: bool = False, reveal: bool = False) -> str:
        """NPC mówi własnym głosem (osobna wiadomość na szynie, tak jak wypowiedź gracza)."""
        npc = self.present_npc
        turn = self.game_state.current_turn
        with self.log.waiting(f"{npc.short_name} się odzywa…"):
            text = self.game_master.play_npc(
                npc,
                table=table,
                history=self.get_visible_history("GM", max_chars=NPC_CONTEXT_CHARS),
                location=self.scenario.location or self.scenario.name,
                mechanics=mechanics,
                opening=opening,
                reveal=reveal,
            ) or "…"
        message = f"„{text}”"
        event_id = self.log.emit("dialog", message, speaker=npc.short_name, turn=turn, speech=text, npc=True)
        self.broadcast_message({"turn": turn, "speaker": npc.short_name, "type": "dialog", "content": message,
                                "visible_to": ["all"], "event_id": event_id, "npc": True})
        self.chronicle_rag.add_entry(f"[Tura {turn}] {npc.short_name} (NPC): {message}")
        return text

    def _npc_leaves(self, text: str) -> None:
        if self.present_npc is None:
            return
        self.game_state.remove_npc(self.present_npc.name)
        self._say("system", "System", text)
        self.chronicle_rag.add_entry(f"[Tura {self.game_state.current_turn}] {text}")
        if self.present_npc.short_name not in self._gone_npcs:
            self._gone_npcs.append(self.present_npc.short_name)
        self.present_npc = None
        self._npc_replies = 0

    def _npc_hint(self) -> str:
        """
        Dla gracza: kto spoza drużyny stoi obok (żeby mógł się do niego zwrócić, targować albo grozić)
        i kto już odszedł (gracze dalej rozmawiali z Maru kilka tur po jej odejściu).
        """
        hint = ""
        if self._gone_npcs:
            hint += (f"\n\nNie ma już z wami: {', '.join(self._gone_npcs)} - odeszli. "
                     "Nie zwracaj się do nich, nie usłyszą.")
        npc = self.present_npc
        if npc is not None:
            hint += (f"\n\nObok was stoi {npc.label()} - postać spoza drużyny ({npc.disposition} wobec was). "
                     f"Możesz z nią rozmawiać, targować się, kpić albo grozić; nie ufaj jej na słowo.")
        return hint

    def _remember_line(self, line: str) -> None:
        """Ostatnie kwestie całej drużyny - gracze mają nie kopiować ani cudzych, ani swoich zwrotów."""
        if line:
            self._party_lines = (self._party_lines + [line])[-PARTY_LINES_KEPT:]

    @staticmethod
    def _short(text: str, limit: int = 40) -> str:
        """Skraca opis czynności do pełnych słów (etykieta testu w zapisie mechaniki)."""
        text = text.strip().rstrip(".")
        if len(text) <= limit:
            return text
        return text[:limit].rsplit(" ", 1)[0].rstrip(",;:") + "…"

    def _gm_history(self) -> str:
        """Przebieg sesji dla GM: streszczenie kroniki i ostatnie wiadomości (bez bieżącej rundy graczy)."""
        recent = self.get_visible_history("GM", max_chars=GM_CONTEXT_CHARS)
        summary = self.chronicle_rag.latest_summary()
        return f"Streszczenie: {summary}\n{recent}" if summary else recent

    def _next_threat(self) -> str:
        """Opis najbliższego starcia ze scenariusza (GM może je zapowiadać, zanim system wprowadzi wrogów)."""
        if not self._pending_encounters:
            return ""
        key, _ = self._pending_encounters[0]
        return ENEMY_TEMPLATES.get(key, (key,))[0]

    def _attack_option(self) -> str:
        """Opcja ataku z imionami wrogów (gracze pisali \"Atakuję Theron\", gdy nie znali celu)."""
        names = [e.name for e in self.game_state.alive_enemies()]
        targets = ", ".join(names) if names else "wskaż wroga po imieniu"
        return f"Atak na wroga: {targets} (nigdy na towarzysza z drużyny)"

    def _player_status(self, player_state: PlayerState) -> str:
        status = f"Twój stan: HP {player_state.hp}/100, ekwipunek: {', '.join(player_state.inventory) or 'pusty'}."
        allies = [p.name for p in self.game_state.players if p is not player_state]
        if allies:
            status += f" Walczysz ramię w ramię z: {', '.join(allies)}."
        enemies = self.game_state.alive_enemies()
        if enemies:
            status += " Wrogowie: " + ", ".join(f"{e.name} (HP {e.hp}/{e.max_hp})" for e in enemies) + "."
            recent = [a["kind"] for a in self.action_log if a["player"] == player_state.name][-2:]
            if recent == ["defend", "defend"]:
                # W walce z wilkiem gracze bronili się 6 tur z rzędu, aż wilk uciekł - sama obrona nic nie daje.
                status += " Bronisz się już kolejną turę - sama obrona nie pokona wroga, rozważ atak."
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
                self.log.emit("system", f"{player_state.name} jest nieprzytomny", turn=self.game_state.current_turn)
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
            with self.log.waiting(f"{player_state.name} wybiera akcję…"):
                action = player_agent.decide_action(
                    situation=f"{situation}\n\n{self._player_status(player_state)}",
                    available_actions=[self._attack_option(), "Obrona",
                                       "Użyj przedmiotu ze swojego ekwipunku (nazwij go)",
                                       "Podaj przedmiot ze swojego ekwipunku towarzyszowi (nazwij przedmiot i komu; mikstura go leczy)",
                                       "Uciekaj"],
                    recent=self._party_lines,
                    absent=self._gone_npcs,
                )
            self._remember_line(extract_spoken(action))
            turn = self.game_state.current_turn

            # Akcja gracza trafia na szynę dopiero po rozstrzygnięciu (GM widzi ją w prompcie osobno),
            # ale w terminalu i raporcie pokazujemy ją od razu.
            action_id = self.log.emit("action", action, speaker=player_state.name, turn=turn)

            # GM przetwarza akcję (mechanika w kodzie, potem narracja)
            with self.log.waiting("Mistrz Gry rozstrzyga…"):
                result = self.process_player_action(action, player_state.name)
            if self.last_resolution and self.last_resolution.lines:
                self.log.emit("mechanics", speaker=player_state.name, turn=turn, lines=self.last_resolution.lines)
            narration_id = self.log.emit("narration", result, speaker="GM", turn=turn)
            for name, changes in self.last_state_changes.items():
                self.log.emit("state_change", speaker=name, turn=turn, changes=changes)

            # Broadcast: najpierw akcja gracza, potem narracja GM (to ona jest ilustrowana)
            for kind, speaker, content, event_id in (
                ("action", player_state.name, action, action_id),
                ("narration", "GM", result, narration_id),
            ):
                self.broadcast_message({
                    "turn": turn,
                    "speaker": speaker,
                    "type": kind,
                    "content": content,
                    "visible_to": ["all"],
                    "event_id": event_id,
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

    def _enemies_losing(self) -> bool:
        """
        Czy wrogowie przegrywają: mają mniejszą część zdrowia niż drużyna (polegli liczą się jako 0 HP).
        Tylko wtedy wycofują się po limicie rund - wygrywający potwór nie ucieka od pokonanej drużyny.
        """
        enemies = [n for n in self.game_state.active_npcs if n.hostile]
        players = self.game_state.players
        if not enemies or not players:
            return True
        enemy_share = sum(max(e.hp, 0) for e in enemies) / max(1, sum(e.max_hp for e in enemies))
        party_share = sum(max(p.hp, 0) for p in players) / (MAX_PLAYER_HP * len(players))
        return enemy_share <= party_share

    def _maybe_leave_turn_based(self) -> None:
        """Koniec starcia (wrogowie pokonani albo wycofani) lub, bez wrogów, powrót do rozmowy po kilku rundach."""
        if self.is_game_over():
            return
        if self._encounter_started():
            if not self.game_state.alive_enemies():
                self._end_encounter(won=True)
            elif self._encounter_rounds >= MAX_ENCOUNTER_ROUNDS and self._enemies_losing():
                self._end_encounter(won=False)
        elif self._turn_rounds >= TURN_ROUNDS_BEFORE_FREE:
            self.log.emit("system", "Mistrz Gry kończy scenę – wracacie do swobodnej rozmowy",
                          turn=self.game_state.current_turn)
            self.game_state.conversation_mode = ConversationMode.FREE
            self._free_conv_start = len(self.message_history)
            self._free_beats = 0
            self._turn_rounds = 0

    def display_game_state(self, final: bool = False):
        """Wyświetla aktualny stan gry (terminal i raport sesji)."""
        gs = self.game_state
        self.log.emit(
            "status",
            turn=gs.current_turn,
            players=[{"name": p.name, "hp": p.hp, "max_hp": 100, "active": p.active, "inventory": list(p.inventory)}
                     for p in gs.players],
            enemies=[{"name": e.name, "hp": e.hp, "max_hp": e.max_hp} for e in gs.alive_enemies()],
            difficulty=gs.difficulty,
            mode=gs.conversation_mode.value,
            final=final,
        )

    def run_session(self, max_turns: int = 10, free_exchanges: int = 2) -> str:
        """Prowadzi grę do końca (porażka, zwycięstwo albo limit tur). Zwraca wynik: victory | defeat | limit."""
        for _ in range(max_turns):
            if self.is_finished():
                break
            free = self.game_state.conversation_mode == ConversationMode.FREE
            self.log.emit("phase", turn=self.game_state.current_turn, phase="free" if free else "combat")
            self.display_game_state()
            if free:
                self.run_free_conversation(max_exchanges=free_exchanges)
            else:
                self.run_turn_based_round()
            self.log.checkpoint()
        self.display_game_state(final=True)
        self.log.checkpoint()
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
            if self.metrics.encounters_won < self._encounters_resolved:
                return "Drużyna przetrwała wszystkie zagrożenia (część wrogów uciekła). Przygoda zakończona sukcesem!"
            return "Wszystkie zagrożenia pokonane. Przygoda zakończona sukcesem!"
        return "Limit tur wyczerpany - przygoda pozostała nieukończona."
