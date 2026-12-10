import random
import re
from collections import Counter
from dataclasses import dataclass, field

from src.rags.lore_rag import LoreRAG
from src.rags.npc_rag import NpcRAG
from src.rags.judge_rag import JudgeRAG
from src.rags.combat_rag import CombatRAG
from src.rags.chronicle_rag import ChronicleRAG
from src.agents.game_master_agent import GameMasterAgent
from src.agents.player_agent import INTENTS, TABLE_TALK_TRIGGERS, PlayerAgent, action_body as extract_spoken, name_pattern
from src.game_state.combat import (
    Resolution,
    difficulty_delta,
    extract_declared_action,
    free_deed_intent,
    heuristic_intent,
    morale_check,
    resolve_enemy_turn,
    resolve_player_action,
)
from src.game_state.game_state import GameState, GameVibe, ConversationMode, NpcState, PlayerState
from src.game_state.mechanics import ENEMY_ATTACKS, ENEMY_TEMPLATES, HEAL_ITEMS, create_enemies, pick_weapon, skill_check
from src.game_state.npcs import NpcProfile, find_profile, load_npc_profiles
from src.game_state.party import select_party
from src.game_state.scenario import (
    VIBE_SETTINGS, Scenario, Scene, load_scenario, load_vibe_profile, matches_avoid, matches_goal, visible_gm_notes,
)
from src.game_state.state_updater import MAX_HP as MAX_PLAYER_HP, apply_state_update
from src.image_gen import ImageGenConfig, IllustrationPipeline
from src.session import SessionLog
from .metrics import SessionMetrics

# Po tylu rundach turowych bez wrogów GM wraca do rozmowy swobodnej (inaczej tryb turowy trwałby do końca sesji).
TURN_ROUNDS_BEFORE_FREE = 3
# Po tylu rundach starcia wrogowie, którzy przegrywają, wycofują się. Ci, którzy wygrywają, walczą dalej:
# wcześniej troll z 34/78 HP "uciekał" od jednej rannej łuczniczki i gra liczyła to jako zwycięstwo.
MAX_ENCOUNTER_ROUNDS = 6
# Powyżej tylu wpisów dziennik jest kompresowany przez Kronikarza.
JOURNAL_COMPRESS_THRESHOLD = 40
# Tyle znaków historii (całych wiadomości) widzi gracz AI.
PLAYER_CONTEXT_CHARS = 1200
# Tyle znaków historii widzi Mistrz Gry odpowiadający w rozmowie swobodnej.
GM_CONTEXT_CHARS = 1500
# Ile odpowiedzi MG trwa scena, zanim zagrożenie przyjdzie samo albo drużyna ruszy dalej: (min, max), każda
# granica losowana z przedziału przy wejściu w scenę - sceny nie mają sztywnej długości.
SCENE_BEATS = {
    "eksploracja": ((1, 2), (2, 4)),
    "spotkanie": ((2, 3), (3, 6)),
    "walka": ((1, 2), (2, 3)),
    "odpoczynek": ((1, 1), (1, 2)),
    "finał": ((1, 2), (2, 4)),
}
# Po walce: krótka rozmowa (oddech, łup, opatrunki), zanim drużyna ruszy dalej.
AFTER_COMBAT_BEATS = ((1, 1), (1, 3))
# W finale po walce: tyle rund na wykonanie celu, potem drużyna odchodzi z niczym.
FINALE_EXTRA_BEATS = (2, 4)
# Nieudana próba celu nie kończy przygody (w 5. sesji jeden rzut 2 na k20 i drużyna odeszła z niczym): drużyna
# odchodzi dopiero po tylu nieudanych próbach albo gdy w finale minie tyle odpowiedzi MG bez żadnej próby.
MAX_GOAL_ATTEMPTS = 3
FINALE_HARD_CAP = 8
# Spodziewana liczba tur na jedno starcie razem z rozmową przed nim (do rozkładu ilustracji).
TURNS_PER_ENCOUNTER = 10
# Cierpliwość napotkanej postaci (ile razy się odezwie, zanim sama odejdzie), losowana przy spotkaniu.
NPC_PATIENCE = (3, 6)
# Tyle znaków historii widzi model grający NPC.
NPC_CONTEXT_CHARS = 800
# Oferta za informację od NPC (zapłata, przysługa) - wtedy postać może zdradzić, co wie.
NPC_OFFER = re.compile(r"\b(złot\w*|monet\w*|zapłac\w*|płac\w*|nagrod\w*|przysług\w*|sakiewk\w*|dam ci|dostaniesz|"
                       r"chleb\w*|jedzeni\w*|prowiant\w*)", re.IGNORECASE)
# Tyle ostatnich kwestii drużyny gracz ma nie powtarzać (także cudzych).
PARTY_LINES_KEPT = 6
# Spontaniczność przy stole. Wcześniej każdy gracz mówił w rundzie dokładnie raz, zawsze w tej samej kolejności,
# a MG odpowiadał dopiero po wszystkich - w 100% rund. Teraz liczba wypowiedzi, kolejność, milczenie, odpowiedzi
# do adresata, wtrącenia NPC i szybkie odpowiedzi MG są losowane z wag zależnych od postaci i sytuacji.
VERBOSITY_WEIGHT = {"małomówny": 0.6, "zwięzły": 1.0, "gadatliwy": 1.5}
DEFAULT_TABLE_MIX = {"zaczepka": 2, "plan": 2, "wsparcie": 1.5, "obserwacja": 2, "pytanie": 1, "żart": 1, "cel": 0.8,
                     "ominięcie": 1.2}
# Omijanie zagrożeń: w poprzednich sesjach drużyna ani razu nie spróbowała ominąć wroga, bo nie wiedziała, że może.
# Gdy scena ma zagrożenie do ominięcia, waga intencji „ominięcie” z persony rośnie tyle razy (złodziej i tropicielka
# próbują często, wojownik rzadko), a po pierwszej odpowiedzi MG - jeszcze raz tyle (zagrożenie już dało o sobie znać).
AVOID_INTENT_BOOST = 1.5
AVOID_EXAMPLES = {
    "skradanie": "skradam się bokiem, w cieniu drzew",
    "przekonanie": "przekonuję go, żeby nas przepuścił",
    "przekupstwo": "rzucam mu kawał suszonego mięsa",
    "odwrócenie uwagi": "rzucam kamień w krzaki, żeby odciągnąć uwagę",
}
QUICK_ANSWER_CHANCE = 0.45      # MG odpowiada na pytanie od razu, a nie na końcu rundy
TABLE_TALK_CHANCE = 0.12        # ktoś rzuca kwestię poza postacią
TABLE_TALK_ON_EXTREME_ROLL = 0.6  # ... a po rzucie 20 albo 1 - zwykle
INITIATIVE_CHANCE = 0.35        # pierwsza wypowiedź w rundzie to propozycja planu
SPOTLIGHT_CHANCE = 0.55         # MG kończy pytaniem do konkretnej postaci
CLUE_CHANCE = 0.3               # MG pokazuje trop, choć nikt go nie wypracował
SILENT_COMBAT_TURN_CHANCE = 0.3  # gracz w walce tylko działa, nic nie mówi
FINISHER_CHANCE = 0.6           # po powaleniu wroga MG pyta: „Jak go wykańczasz?”
REST_HP_SHARE = 0.6             # poniżej takiego udziału zdrowia drużyna robi postój po walce
FINISHER_QUESTIONS = (
    "{target} chwieje się i ledwo stoi. {name}, jak go wykańczasz?",
    "{target} jest Twój, {name}. Jak to robisz?",
    "Ostatni cios należy do Ciebie, {name}. Jak kończysz z {target}?",
)
# Gdy nic już nie broni celu finału, MG mówi to wprost (w 4. sesji drużyna oglądała wolny kamień i odeszła z niczym).
GOAL_QUESTIONS = (
    "Nic już nie stoi między wami a celem: {goal}. Co robicie?",
    "Droga wolna - {goal} jest w waszym zasięgu. Kto to zrobi i jak?",
    "Teraz albo nigdy: {goal}. Co robicie?",
)
SPOTLIGHT_QUESTIONS = ("{name}, co robisz?", "{name}, a ty?", "Co robisz, {name}?", "{name}, twój ruch.")
NPC_LEAVES = (
    "{name} uznaje rozmowę za skończoną i odchodzi.",
    "{name} odchodzi, mamrocząc coś pod nosem.",
    "{name} ma was dość i odchodzi swoją drogą.",
    "{name} odwraca się i znika tam, skąd przyszedł.",
)
REST_SCENE = Scene(title="Postój", kind="odpoczynek",
                   description="Krótki postój po walce: chwila oddechu, opatrywanie ran, rozmowa przy przygasłej pochodni.")
EXTREME_ROLL = re.compile(r"k20=(?:20|1)\b")


@dataclass
class TableRound:
    """Jedna runda rozmowy swobodnej: kto co powiedział i zrobił oraz co z tego wynikło."""

    lines: list[str] = field(default_factory=list)
    mechanics: list[str] = field(default_factory=list)
    questions: list[str] = field(default_factory=list)   # pytania do MG bez odpowiedzi
    spoken: Counter = field(default_factory=Counter)
    check_success: bool = False
    provoked: bool = False      # ktoś zaatakował albo spartaczył skradanie - zagrożenie rusza
    avoided: bool = False       # drużyna ominęła zagrożenie tej sceny
    goal_done: bool = False
    extreme_roller: str = ""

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
        self._npc_profiles = load_npc_profiles()
        self.present_npc: NpcProfile | None = None
        self._npc_replies = 0
        self._npc_patience = NPC_PATIENCE[1]
        self._npc_revealed = False
        # Losowość przy stole (kto mówi, ile, czy MG odpowiada od razu) ma własny generator - rzuty kośćmi
        # zostają powtarzalne przy tym samym ziarnie.
        self.table_rng = random.Random(None if seed is None else f"{seed}-table")
        # Sceny przygody: miejsce, tropy, ewentualni wrogowie i NPC. Finał ma cel, bez którego nie ma zwycięstwa.
        self.scenes: list[Scene] = self.scenario.scenes_or_legacy()
        self.scene: Scene | None = None
        self._scene_index = -1
        self._scene_entered = False
        self._scene_pending: list[tuple[str, int]] = []
        self._scene_clues: list[str] = []
        self._scene_beats = 0
        self._scene_min = self._scene_max = 1
        self._scene_fought = False
        self._goal_done = False
        self._goal_attempts = 0
        self._adventure_over = False
        self._avoided: list[str] = []          # zagrożenia, które drużyna ominęła
        self._initiative: list[str] = []       # kolejność w bieżącej walce
        self._finisher_line: tuple[str, str] | None = None
        self._recently_downed: list[str] = []
        self._table_talk: list[str] = []          # kwestie „przy stole” (nie mogą się powtarzać)
        self._table_topics: Counter = Counter()   # tematy kwestii „przy stole” (wybierany najrzadszy)
        self._morale_notes: list[str] = []
        self._morale_checked: set[str] = set()   # wrogowie, którzy już sprawdzali morale po utracie połowy HP
        if self.scenes:
            self._set_scene(0)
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
        finisher = self._finisher(player_state, resolution) if player_state is not None else ""
        if finisher:
            # Prawdziwy MG po powaleniu wroga pyta gracza, jak go wykańcza - opis należy do gracza.
            self.chronicle_rag.add_entry(f"[Tura {self.game_state.current_turn}] {player_name}: {action}")
            self.chronicle_rag.add_entry(f"[Tura {self.game_state.current_turn}] Mechanika: {mechanics}")
            self.action_log.append({"turn": self.game_state.current_turn, "player": player_name, "action": action,
                                    "kind": resolution.kind, "attacks": resolution.attacks, "hits": resolution.hits,
                                    "narration": finisher})
            self.last_state_changes = {}
            return finisher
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

    def _finisher(self, player_state: PlayerState, resolution: Resolution) -> str:
        """Pytanie MG „jak go wykańczasz?” po powaleniu wroga; odpowiedź gracza trafia do `_finisher_line`."""
        self._finisher_line = None
        agent = self._agent(player_state.name)
        if not resolution.defeated or agent is None or self.table_rng.random() >= FINISHER_CHANCE:
            return ""
        target = resolution.defeated[0]
        question = self.table_rng.choice(FINISHER_QUESTIONS).format(target=target, name=player_state.name)
        with self.log.waiting(f"{player_state.name} opisuje cios…"):
            move = agent.finishing_move(self._situation_for(player_state.name, ""), target,
                                        pick_weapon(player_state.inventory)[0])
        if not move:
            return ""
        self._finisher_line = (player_state.name, move)
        self.chronicle_rag.add_entry(f"[Tura {self.game_state.current_turn}] {player_state.name}: {move}")
        return question

    def _agent(self, name: str) -> PlayerAgent | None:
        return next((p for p in self.players if p.persona["name"] == name), None)

    def _state(self, name: str) -> PlayerState | None:
        return next((p for p in self.game_state.players if p.name == name), None)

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
        if self._scene_pending:
            key, base_count = self._scene_pending.pop(0)
            if (key, base_count) in self._pending_encounters:
                self._pending_encounters.remove((key, base_count))
        elif self._pending_encounters:
            key, base_count = self._pending_encounters.pop(0)
        else:
            return
        if self.present_npc is not None:
            self._npc_leaves(f"{self.present_npc.short_name} cofa się i znika, zanim dojdzie do walki.")
        self.game_state.conversation_mode = ConversationMode.TURN_BASED
        self._turn_rounds = 0
        settings = VIBE_SETTINGS[self.vibe]
        if self.vibe == GameVibe.CHAOTIC:
            count = self.rng.randint(settings.min_enemies, settings.max_enemies)
        else:
            count = max(settings.min_enemies, min(settings.max_enemies, base_count))
        self.game_state.active_npcs = [n for n in self.game_state.active_npcs if n.active]
        enemies = create_enemies(key, count, self.game_state.difficulty, party_size=len(self.game_state.players))
        self._morale_checked = set()
        self._morale_notes: list[str] = []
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
        # Inicjatywa: kolejność w tej walce losowana k20 + premia (a nie zawsze ta sama kolejność drużyny).
        rolls = {p.name: self.rng.randint(1, 20) + p.attack_bonus for p in self.game_state.players if p.active}
        self._initiative = sorted(rolls, key=lambda name: -rolls[name])
        if len(self._initiative) > 1:
            self.log.emit("system", "Kolejność w walce: " + ", ".join(self._initiative), turn=self.game_state.current_turn)

    def _enemy_labels(self) -> list[str]:
        """Żywi wrogowie z opisem, czym walczą (dla narratora)."""
        return [f"{e.name} (walczy: {ENEMY_ATTACKS.get(e.kind, 'bronią')})" for e in self.game_state.alive_enemies()]

    def _enemy_phase(self) -> None:
        """Wrogowie atakują graczy (rzuty w kodzie); GM opisuje przebieg kontrataku."""
        standing = {p.name for p in self.game_state.players if p.active}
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
        downed = [p.name for p in self.game_state.players if p.name in standing and not p.active]
        if downed:
            self._recently_downed = downed
            self._react_to_downed(downed[0])

    def _react_to_downed(self, name: str) -> None:
        """Ktoś z drużyny odruchowo reaguje na upadek towarzysza (wcześniej walka toczyła się, jakby nic się nie stało)."""
        witnesses = [p for p in self.players if p.persona["name"] != name and (self._state(p.persona["name"]) or
                                                                                 PlayerState(name="")).active]
        if not witnesses:
            return
        agent = self.table_rng.choice(witnesses)
        speaker = agent.persona["name"]
        with self.log.waiting(f"{speaker} reaguje…"):
            line = agent.react(f"{name} pada nieprzytomny na ziemię w środku walki.")
        if not line:
            return
        self._remember_line(line)
        turn = self.game_state.current_turn
        message = f"„{line}”"
        event_id = self.log.emit("dialog", message, speaker=speaker, turn=turn, speech=line, reaction=True)
        self.broadcast_message({"turn": turn, "speaker": speaker, "type": "dialog", "content": message,
                                "visible_to": ["all"], "event_id": event_id})
        self.chronicle_rag.add_entry(f"[Tura {turn}] {speaker}: {message}")

    def _end_encounter(self, won: bool) -> None:
        """Kończy starcie: dostosowuje trudność i wraca do rozmowy swobodnej."""
        self._encounters_resolved += 1
        if won:
            self.metrics.encounters_won += 1
        old = self.game_state.difficulty
        self.game_state.adjust_difficulty(difficulty_delta(self.game_state))
        self.metrics.difficulty_history.append(self.game_state.difficulty)
        broken = any(n.hostile and n.status for n in self.game_state.active_npcs)
        outcome = ("wrogowie się wycofują" if not won else
                   "wrogowie pokonani lub złamani" if broken else "wrogowie pokonani")
        self.log.emit("system", f"Koniec starcia: {outcome} (trudność {old} -> {self.game_state.difficulty})",
                      turn=self.game_state.current_turn, won=won)
        # Wynik starcia trafia na szynę (widzą go gracze i GM) - wcześniej po ucieczce wilka wszyscy
        # rozmawiali tak, jakby nadal stał obok.
        hostile = [n for n in self.game_state.active_npcs if n.hostile]
        fled = [n.name for n in hostile if n.active or n.status == "uciekł"]
        fallen = [n.name for n in hostile if not n.active and not n.status]
        surrendered = [n.name for n in hostile if n.status == "poddał się"]
        parts = []
        if fallen:
            parts.append(f"Pokonani: {', '.join(fallen)} - leżą na ziemi i już nie wstaną.")
        if surrendered:
            parts.append(f"Poddali się: {', '.join(surrendered)} - klęczą rozbrojeni i proszą o litość; "
                         "drużyna decyduje, co z nimi zrobić.")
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
        self._initiative = []
        self._after_scene_threat()
        self._maybe_plan_rest()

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
        Rozmowa swobodna jak przy prawdziwym stole. W każdej rundzie kod losuje, ile padnie wypowiedzi i kto mówi:
        ktoś odezwie się dwa razy, ktoś milczy, zagadnięty zwykle odpowiada, NPC wtrąca się, gdy ktoś się do niego
        zwróci, a MG czasem odpowiada na pytanie od razu. Na końcu rundy MG opisuje skutki i decyduje, czy
        drużyna wchodzi w zagrożenie, zostaje, czy rusza do następnej sceny.
        """
        self._ensure_scene()
        for _ in range(max_exchanges):
            if self.is_finished() or self.game_state.conversation_mode != ConversationMode.FREE:
                break
            turn = self.game_state.current_turn
            history = self._gm_history()   # przed wypowiedziami tej rundy - te GM dostaje osobno
            table = self._play_table_round(turn, history)
            if not table.lines:
                break
            self._maybe_table_talk(table, turn)
            self._scene_beats += 1
            self._free_beats += 1
            if table.goal_done:
                self._complete_goal(table)
            if table.avoided:
                self._avoid_threat()
            pending = bool(self._scene_pending)
            # W spotkaniu wrogowie czekają: walka tylko po prowokacji albo decyzji MG, inaczej drużyna odchodzi.
            peaceful = self.scene is not None and self.scene.kind == "spotkanie"
            final_beat = pending and not table.provoked and not peaceful and self._scene_beats >= self._scene_max
            spotlight = self._spotlight(table) if not final_beat and self.table_rng.random() < SPOTLIGHT_CHANCE else ""
            length = ("long" if table.mechanics or len(table.lines) >= 5 else
                      "short" if len(table.lines) <= 2 and not table.questions else "normal")
            npc_label = self.present_npc.label() if self.present_npc is not None else ""
            with self.log.waiting("Mistrz Gry odpowiada…"):
                reply, tag = self.game_master.respond_to_table(
                    turns="\n".join(table.lines),
                    history=history,
                    location=self.scenario.location or self.scenario.name,
                    goal=self.scenario.goal,
                    mechanics="\n".join(table.mechanics),
                    threat=self._threat_for_gm(peaceful),
                    secret_notes=self._secret_notes(),
                    final_beat=final_beat,
                    aftermath=self._aftermath,
                    npc=npc_label,
                    gone=self._gone_npcs,
                    scene=self._scene_brief(),
                    questions=table.questions,
                    clue=self._take_clue(table),
                    spotlight=spotlight,
                    length=length,
                    can_move_on=self._can_move_on(),
                )
            goal_now = self._next_scene_goal_hint()
            if goal_now and not table.goal_done:
                reply = f"{reply}\n\n{self.table_rng.choice(GOAL_QUESTIONS).format(goal=goal_now)}".strip()
            elif spotlight and not re.search(rf"{re.escape(spotlight)}[^.!]*\?\s*$", reply):
                reply = f"{reply}\n\n{self.table_rng.choice(SPOTLIGHT_QUESTIONS).format(name=spotlight)}".strip()
            self._say("narration", "GM", reply)
            self.chronicle_rag.add_entry(f"[GM]: {reply}")
            self._maybe_npc_leaves()
            if self._adventure_over:
                break
            if self._scene_pending:
                # Walka zaczyna się, gdy MG uzna, że drużyna weszła w zagrożenie, gdy ktoś je sprowokował,
                # albo gdy scena trwa już dość długo - tempo pilnuje MG, nie przypadkowe słowa graczy.
                ready = tag == "STARCIE" and self._scene_beats >= self._scene_min
                if ready or table.provoked or final_beat:
                    reason = ("drużyna sama prowokuje zagrożenie" if table.provoked else
                              "drużyna wchodzi w zagrożenie" if ready else "zagrożenie nadchodzi")
                    self.log.emit("system", f"Mistrz Gry kończy rozmowę swobodną – {reason}", turn=turn)
                    self._start_encounter()
                    break
                if peaceful and (self._scene_beats >= self._scene_max or
                                 tag == "RUSZAMY" and self._scene_beats >= self._scene_min):
                    self._avoid_threat(peaceful=True)
            elif ((tag == "RUSZAMY" and self._scene_beats >= self._scene_min) or self._scene_beats >= self._scene_max)                     and not self._goal_still_reachable():
                self._advance_scene()
                if self._adventure_over:
                    break

        self.game_state.next_turn()
        self._maybe_compress_journal()

    # ------------------------------------------------------------------
    # Sceny
    # ------------------------------------------------------------------

    def _set_scene(self, index: int) -> None:
        """Ustawia stan sceny (bez komunikatów - te wysyła `_ensure_scene` przy pierwszej rozmowie w scenie)."""
        scene = self.scenes[index]
        self._scene_index = index
        self.scene = scene
        self._scene_entered = False
        self._scene_pending = list(scene.enemies)
        self._scene_clues = list(scene.clues)
        self._scene_fought = False
        self._draw_scene_beats(SCENE_BEATS.get(scene.kind, SCENE_BEATS["eksploracja"]))

    def _draw_scene_beats(self, bounds: tuple[tuple[int, int], tuple[int, int]]) -> None:
        (lo_min, lo_max), (hi_min, hi_max) = bounds
        self._scene_beats = 0
        self._scene_min = self.table_rng.randint(lo_min, lo_max)
        self._scene_max = max(self._scene_min, self.table_rng.randint(hi_min, hi_max))

    def _ensure_scene(self, narrate: bool = True) -> None:
        """Wejście w bieżącą scenę: nagłówek, opis miejsca (MG), postój albo spotkanie z postacią niezależną."""
        if self.scene is None or self._scene_entered:
            return
        self._scene_entered = True
        scene = self.scene
        npc = find_profile(scene.npc, self._npc_profiles) if scene.npc else None
        if scene.description or len(self.scenes) > 1 and scene.kind != "walka":
            self.log.emit("system", f"Scena: {scene.title}", turn=self.game_state.current_turn)
        if scene.kind == "odpoczynek":
            self._short_rest()
        npc_in_narration = False
        if narrate and scene.description and self._scene_index > 0:
            with self.log.waiting("Mistrz Gry opisuje nowe miejsce…"):
                text = self.game_master.narrate_scene(
                    scene.title, scene.description, previous=self._cut_at_sentence(self._gm_history(), 600),
                    npc=f"{npc.label()} - {npc.description}" if npc else "",
                )
            self._say("narration", "GM", text, illustrate_first=True)
            self.chronicle_rag.add_entry(f"[GM]: {text}")
            npc_in_narration = npc is not None
        if npc is not None:
            self._meet_npc(npc, narrated=npc_in_narration)

    def _advance_scene(self) -> None:
        """Drużyna rusza dalej: następna scena albo koniec przygody (po ostatniej scenie)."""
        if self.present_npc is not None:
            self._npc_leaves(f"{self.present_npc.short_name} zostaje w tyle.")
        if self._scene_index + 1 >= len(self.scenes):
            if self.scene is not None and self.scene.goal and not self._goal_done:
                self._say("system", "System", f"Drużyna odchodzi, nie dokonawszy tego, po co przyszła: {self.scene.goal}.")
            self._adventure_over = True
            return
        if self.scenes[self._scene_index + 1].kind != "odpoczynek":
            self._aftermath = ""   # poprzednia walka nie dotyczy już nowego miejsca
        self._set_scene(self._scene_index + 1)
        self._free_beats = 0
        self._ensure_scene()

    def _scene_brief(self) -> str:
        if self.scene is None:
            return ""
        brief = f"{self.scene.title}: {self.scene.description}" if self.scene.description else self.scene.title
        if self.scene.goal and not self._goal_done:
            brief += f" Tu drużyna może wykonać swój cel: {self.scene.goal}."
        return brief

    def _can_move_on(self) -> bool:
        """Czy drużyna może już ruszyć dalej (bez czekającego zagrożenia; w finale - dopiero po walce)."""
        if self._scene_pending or self.scene is None:
            return False
        return self._scene_beats >= self._scene_min

    def _goal_still_reachable(self) -> bool:
        """Czy drużyna w finale wciąż może spróbować celu (nieudana próba nie kończy przygody)."""
        if self.scene is None or not self.scene.goal or self._goal_done or self._scene_pending:
            return False
        return 0 < self._goal_attempts < MAX_GOAL_ATTEMPTS and self._scene_beats < FINALE_HARD_CAP

    def _next_scene_goal_hint(self) -> str:
        if self.scene is not None and self.scene.goal and not self._goal_done and not self.game_state.alive_enemies():
            return self.scene.goal
        return ""

    def _take_clue(self, table: TableRound) -> str:
        """Jeden trop na odpowiedź MG - gdy drużyna go wypracowała (udany test, pytanie) albo czasem sam z siebie."""
        if not self._scene_clues:
            return ""
        if table.check_success or table.questions or self.table_rng.random() < CLUE_CHANCE:
            return self._scene_clues.pop(0)
        return ""

    def _spotlight(self, table: TableRound) -> str:
        """Postać, która w tej rundzie mówiła najmniej (MG oddaje jej głos pytaniem)."""
        active = [p.name for p in self.game_state.players if p.active]
        if len(active) < 2:
            return ""
        quiet = min(table.spoken[name] for name in active)
        return self.table_rng.choice([name for name in active if table.spoken[name] == quiet])

    def _after_scene_threat(self) -> None:
        """Po walce albo ominięciu zagrożenia scena trwa jeszcze chwilę (łup, oddech), a w finale - do celu."""
        self._scene_fought = True
        if self.scene is not None and self.scene.goal and not self._goal_done:
            self._scene_beats = 0
            self._scene_min = 1
            self._scene_max = self.table_rng.randint(*FINALE_EXTRA_BEATS)
        else:
            self._draw_scene_beats(AFTER_COMBAT_BEATS)

    def _maybe_plan_rest(self) -> None:
        """Po ciężkiej walce drużyna robi postój (opatrunki, rozmowa), zanim ruszy dalej."""
        players = self.game_state.players
        if not players or self.scene is None or self.scene.goal or self.is_game_over():
            return
        share = sum(p.hp for p in players) / (MAX_PLAYER_HP * len(players))
        nxt = self.scenes[self._scene_index + 1] if self._scene_index + 1 < len(self.scenes) else None
        if (share < REST_HP_SHARE or any(not p.active for p in players)) and nxt is not None \
                and nxt.kind != "odpoczynek" and self.scene.kind != "odpoczynek":
            self.scenes.insert(self._scene_index + 1, Scene(**{**REST_SCENE.__dict__, "clues": []}))

    def _short_rest(self) -> None:
        """Postój: każdy odzyskuje trochę sił, a nieprzytomni wracają do przytomności (opatrzeni przez drużynę)."""
        turn = self.game_state.current_turn
        notes = []
        for player in self.game_state.players:
            before = player.hp
            if not player.active:
                player.active = True
                player.hp = max(player.hp, 10)
                notes.append(f"{player.name} odzyskuje przytomność")
            gain = self.rng.randint(5, 12)
            player.hp = min(MAX_PLAYER_HP, player.hp + gain)
            if player.hp != before:
                self.log.emit("state_change", speaker=player.name, turn=turn, changes=[f"HP {before} -> {player.hp}"])
        text = "Postój: chwila oddechu i opatrunki" + (f" - {', '.join(notes)}" if notes else "") + "."
        self._say("system", "System", text)
        self.chronicle_rag.add_entry(f"[Tura {turn}] {text}")

    def _threat_for_gm(self, peaceful: bool) -> str:
        threat = self._next_threat()
        if threat and peaceful:
            return (f"{threat} (jest w tej scenie, ale na razie nie atakuje - przygląda się drużynie; zaatakuje tylko, "
                    "gdy drużyna go sprowokuje albo rozmowa pójdzie źle - wtedy napisz DALEJ: STARCIE)")
        return threat

    def _avoid_threat(self, peaceful: bool = False) -> None:
        """
        Drużyna ominęła zagrożenie sceny (skradanie, przekonanie, przekupstwo) albo - w spotkaniu - po prostu
        odeszła, nikogo nie prowokując. Walki nie będzie.
        """
        names = [ENEMY_TEMPLATES.get(key, (key,))[0] for key, _ in self._scene_pending]
        for group in self._scene_pending:
            if group in self._pending_encounters:
                self._pending_encounters.remove(group)
            self._encounters_resolved += 1
        self._scene_pending = []
        self._avoided.extend(names)
        if peaceful:
            self._aftermath = f"{', '.join(names)} pozwala drużynie odejść - do walki nie doszło."
            self._say("system", "System", f"Drużyna odchodzi bez walki: {', '.join(names)} nie atakuje.")
        else:
            self._aftermath = f"Drużyna ominęła zagrożenie ({', '.join(names)}) - do walki nie doszło."
            self._say("system", "System", f"Drużyna omija zagrożenie: {', '.join(names)}. Do walki nie dochodzi.")
        self.chronicle_rag.add_entry(f"[Tura {self.game_state.current_turn}] {self._aftermath}")
        self._after_scene_threat()

    def _complete_goal(self, table: TableRound | None = None) -> None:
        self._goal_done = True
        self._adventure_over = True
        goal = self.scene.goal if self.scene is not None else self.scenario.goal
        self._say("system", "System", f"Cel osiągnięty: {goal}.")
        self.chronicle_rag.add_entry(f"[Tura {self.game_state.current_turn}] Cel osiągnięty: {goal}")

    # ------------------------------------------------------------------
    # Runda rozmowy: kto mówi, co robi, co z tego wynika
    # ------------------------------------------------------------------

    def _play_table_round(self, turn: int, history: str) -> TableRound:
        table = TableRound()
        active = [p for p in self.players if (self._state(p.persona["name"]) or PlayerState(name="")).active]
        if not active:
            return table
        size = self._round_size(len(active))
        last = addressed = ""
        for slot in range(size):
            speaker = self._pick_speaker(active, last, addressed, table, slot)
            if speaker is None:
                self._npc_turn(table)
                last, addressed = "NPC", self._addressee(table.lines[-1], "") if table.lines else ""
                continue
            name = speaker.persona["name"]
            replying_to = last if addressed == name and last else ""
            free_turn = self._player_turn(speaker, table, slot, replying_to, turn, history)
            last = name
            addressed = self._addressee(free_turn.speech, name)
            if table.provoked or table.avoided or table.goal_done:
                break
        return table

    def _round_size(self, players: int) -> int:
        """Ile wypowiedzi w rundzie: losowo wokół liczby graczy (czasem jedna, czasem prawie dwa razy więcej)."""
        mean = players + (0.7 if self.present_npc is not None else 0)
        size = round(self.table_rng.gauss(mean, max(1.0, players * 0.6)))
        return max(1, min(2 * players + 1, size))

    def _pick_speaker(self, active: list[PlayerAgent], last: str, addressed: str, table: TableRound,
                      slot: int) -> PlayerAgent | None:
        """Kto mówi teraz (None = postać niezależna). Zagadnięty zwykle odpowiada, gaduły mówią częściej."""
        candidates: list[PlayerAgent | None] = []
        weights: list[float] = []
        for agent in active:
            name = agent.persona["name"]
            weight = VERBOSITY_WEIGHT.get(agent.persona.get("verbosity", ""), 1.0)
            if name == last:
                weight *= 0.12
            if name == addressed:
                weight *= 5
            if not table.spoken[name]:
                weight *= 1.4
            candidates.append(agent)
            weights.append(weight)
        if self.present_npc is not None and last != "NPC":
            candidates.append(None)
            weights.append(6.0 if addressed == "NPC" else 0.5 if slot else 0.25)
        return self.table_rng.choices(candidates, weights=weights)[0]

    def _addressee(self, text: str, speaker: str) -> str:
        """Do kogo mówi wypowiedź: imię towarzysza, "NPC" albo "" (do wszystkich)."""
        if not text:
            return ""
        npc = self.present_npc
        if npc is not None:
            stems = [npc.short_name] + ([npc.role.split()[0]] if npc.role else [])
            if any(name_pattern(stem[:7]).search(text) for stem in stems if stem):
                return "NPC"
        for player in self.game_state.players:
            if player.name != speaker and player.active and name_pattern(player.name).search(text):
                return player.name
        return ""

    def _pick_intent(self, agent: PlayerAgent, slot: int, replying_to: str) -> tuple[str, str]:
        """Co gracz robi w tej wypowiedzi - losowane z wag persony, zmienianych przez sytuację."""
        persona = agent.persona
        name = persona["name"]
        mix = dict(persona.get("table_mix") or DEFAULT_TABLE_MIX)
        if not persona.get("goal"):
            mix.pop("cel", None)
        avoidable = self._avoidable_threat()
        if avoidable:
            boost = AVOID_INTENT_BOOST * (2 if self._scene_beats else 1)
            mix["ominięcie"] = mix.get("ominięcie", DEFAULT_TABLE_MIX["ominięcie"]) * boost
        else:
            mix.pop("ominięcie", None)
        hurt = [p for p in self.game_state.players if p.name != name and (not p.active or p.hp < 45)]
        if hurt:
            mix["rana"] = 5.0
        if self.present_npc is not None:
            mix["npc"] = 3.5
        if self.scene is not None and self.scene.kind == "odpoczynek":
            mix["odpoczynek"] = 4.0
            mix["wsparcie"] = mix.get("wsparcie", 1) * 1.5
        goal = self._next_scene_goal_hint() if not self._scene_pending else ""
        if goal:
            mix["cel_sceny"] = 4.0
        if replying_to:
            mix["odpowiedź"] = 6.0
        if goal and slot == 0:
            key = "cel_sceny"   # cel jest wolny - ktoś w końcu musi po niego sięgnąć
        elif slot == 0 and not replying_to and self.table_rng.random() < INITIATIVE_CHANCE:
            key = "plan"
        else:
            keys = list(mix)
            key = self.table_rng.choices(keys, weights=[mix[k] for k in keys])[0]
        if key == "cel_sceny":
            return key, (f"nic już nie broni celu, po który tu przyszliście ({goal}) - zrób to TERAZ: w ROBIĘ "
                         "napisz konkretnie, co robisz i czym (nie oglądaj, nie badaj - działaj)")
        who = replying_to if key == "odpowiedź" else (min(hurt, key=lambda p: p.hp).name if hurt else "")
        npc = self.present_npc.short_name if self.present_npc is not None else ""
        methods = self.scene.avoid if avoidable else []
        method = self.table_rng.choice(methods) if methods else ""
        return key, INTENTS[key].format(goal=persona.get("goal", ""), npc=npc, who=who, threat=avoidable,
                                        methods=", ".join(methods), example=AVOID_EXAMPLES.get(method, ""))

    def _avoidable_threat(self) -> str:
        """Nazwa zagrożenia tej sceny, jeśli drużyna może je ominąć (scena ma sposób ominięcia), inaczej ""."""
        if not self._scene_pending or self.scene is None or not self.scene.avoid:
            return ""
        return self._next_threat()

    def _player_turn(self, agent: PlayerAgent, table: TableRound, slot: int, replying_to: str, turn: int,
                     history: str):
        name = agent.persona["name"]
        state = self._state(name)
        intent_key, intent = self._pick_intent(agent, slot, replying_to)
        situation = self._situation_for(name, "Rozpoczynacie przygodę...") + self._npc_hint()
        with self.log.waiting(f"{name} się zastanawia…"):
            free_turn = agent.take_free_turn(
                situation, others=[line[2:] for line in table.lines], recent=self._party_lines,
                absent=self._gone_npcs, intent=intent, may_ask=True if intent_key == "pytanie" else None,
                allow_silence=intent_key in ("obserwacja", "wsparcie", "rana", "odpoczynek", "cel_sceny", "ominięcie"),
            )
        self._remember_line(free_turn.speech)
        message = free_turn.as_message()
        event_id = self.log.emit("dialog", message, speaker=name, turn=turn, speech=free_turn.speech,
                                 deed=free_turn.deed, question=free_turn.question, intent=intent_key)
        self.broadcast_message({"turn": turn, "speaker": name, "type": "dialog", "content": message,
                                "visible_to": ["all"], "event_id": event_id})
        self.chronicle_rag.add_entry(f"[Tura {turn}] {name}: {message}")
        table.lines.append(f"- {name}: {message}")
        table.spoken[name] += 1
        if state is not None:
            self._resolve_free_deed(state, free_turn.deed or "", free_turn.speech, table, turn)
        if free_turn.question:
            if self.table_rng.random() < QUICK_ANSWER_CHANCE:
                self._quick_answer(name, free_turn.question, table, history)
            else:
                table.questions.append(f"{name}: {free_turn.question}")
        return free_turn

    def _resolve_free_deed(self, state: PlayerState, deed: str, speech: str, table: TableRound, turn: int) -> None:
        """Czynność w rozmowie: cel sceny, ominięcie zagrożenia, prowokacja, test albo leczenie."""
        if not deed:
            return
        scene = self.scene
        label = f"test ({self._short(deed)})"
        if scene is not None and scene.goal and not self._goal_done and matches_goal(scene, f"{deed} {speech}"):
            if self._scene_pending:
                table.provoked = True   # strażnik celu nie pozwoli go tknąć bez walki
                return
            lines = self._goal_check(state, scene.goal_dc)
            table.goal_done = any("sukces" in line for line in lines)
            self._goal_attempts += 0 if table.goal_done else 1
        elif self._scene_pending and heuristic_intent(deed).kind == "attack":
            table.provoked = True   # zasadzka albo atak - zagrożenie rusza od razu
            return
        elif scene is not None and self._scene_pending and matches_avoid(scene, deed):
            check = skill_check(state.attack_bonus // 2, scene.avoid_dc, self.rng)
            outcome = "sukces" if check.success else "porażka"
            lines = [f"{state.name}: {label} k20={check.roll}+{state.attack_bonus // 2}={check.total} "
                     f"vs DC {check.dc} - {outcome}."]
            table.avoided = check.success
            table.provoked = not check.success   # spartaczone skradanie - zagrożenie was zauważa
        else:
            intent = free_deed_intent(deed)
            if intent is None and heuristic_intent(deed).kind in ("use_item", "give") and \
                    any(key in deed.lower() for key in HEAL_ITEMS):
                intent = heuristic_intent(deed)
            if intent is None:
                return
            resolution = resolve_player_action(state, intent, self.game_state, self.rng, action_text=deed)
            self._record_resolution(resolution)
            # Test dotyczy czynności, więc w zapisie pokazujemy, co postać próbowała zrobić.
            lines = [line.replace("sprawdzenie", label, 1) for line in resolution.lines]
            if not lines:
                return
        self.log.emit("mechanics", speaker=state.name, turn=turn, lines=lines)
        self.chronicle_rag.add_entry(f"[Tura {turn}] Mechanika: {' '.join(lines)}")
        table.mechanics.extend(lines)
        table.check_success = table.check_success or any("sukces" in line for line in lines)
        if any(EXTREME_ROLL.search(line) for line in lines):
            table.extreme_roller = state.name

    def _goal_check(self, state: PlayerState, dc: int) -> list[str]:
        check = skill_check(state.attack_bonus // 2, dc, self.rng)
        outcome = "sukces" if check.success else "porażka"
        return [f"{state.name}: próba celu ({self.scene.goal}) k20={check.roll}+{state.attack_bonus // 2}="
                f"{check.total} vs DC {check.dc} - {outcome}."]

    def _quick_answer(self, asker: str, question: str, table: TableRound, history: str) -> None:
        """MG odpowiada na pytanie od razu, w środku rundy (jak przy stole)."""
        with self.log.waiting("Mistrz Gry odpowiada…"):
            answer = self.game_master.answer_question(
                question, asker, history=f"{history}\n" + "\n".join(table.lines),
                location=self.scenario.location or self.scenario.name, scene=self._scene_brief(),
                secret_notes=self._secret_notes(),
            )
        if answer:
            self._say("narration", "GM", answer)
            self.chronicle_rag.add_entry(f"[GM]: {answer}")
            table.lines.append(f"- Mistrz Gry (odpowiada {asker}): {answer}")

    def _maybe_table_talk(self, table: TableRound, turn: int) -> None:
        """Rozmowa przy stole poza postacią: po rzucie 20 albo 1 zwykle, poza tym rzadko."""
        roller = table.extreme_roller
        chance = TABLE_TALK_ON_EXTREME_ROLL if roller else TABLE_TALK_CHANCE
        if self.table_rng.random() >= chance:
            return
        agent = self._agent(roller) if roller else self.table_rng.choice(self.players)
        if agent is None:
            return
        name = agent.persona["name"]
        roll = re.search(r"k20=(\d+)", " ".join(table.mechanics)) if roller else None
        if roll:
            trigger = f"reakcja na Twój rzut - wypadło {roll.group(1)} na kości"
        else:
            least = min(self._table_topics[t] for t in TABLE_TALK_TRIGGERS)
            topic = self.table_rng.choice([t for t in TABLE_TALK_TRIGGERS if self._table_topics[t] == least])
            self._table_topics[topic] += 1
            trigger = TABLE_TALK_TRIGGERS[topic]
        party = [p.persona["name"] for p in self.players]
        with self.log.waiting(f"{name} (przy stole)…"):
            line = agent.table_talk(self._situation_for(name, ""), trigger, previous=self._table_talk, party=party)
        if not line:
            return
        self._table_talk.append(line)
        event_id = self.log.emit("dialog", f"(przy stole) {line}", speaker=name, turn=turn, speech=line, ooc=True)
        self.broadcast_message({"turn": turn, "speaker": name, "type": "dialog", "content": f"(przy stole) {line}",
                                "visible_to": ["all"], "event_id": event_id, "ooc": True})

    # ------------------------------------------------------------------
    # Postacie niezależne (NPC)
    # ------------------------------------------------------------------

    def _meet_npc(self, npc: NpcProfile, narrated: bool = False) -> None:
        """Postać niezależna w scenie: MG ją przedstawia (o ile nie zrobił tego opis miejsca), potem ona zaczepia."""
        self.present_npc = npc
        self._npc_replies = 0
        self._npc_revealed = False
        self._npc_patience = self.table_rng.randint(*NPC_PATIENCE)
        self.game_state.add_npc(NpcState(name=npc.name, description=npc.role, hostile=False))
        self.metrics.npcs_met += 1
        self.log.emit("system", f"Spotkanie: {npc.label()}", turn=self.game_state.current_turn)
        if not narrated:
            with self.log.waiting(f"Mistrz Gry przedstawia: {npc.short_name}…"):
                arrival = self.game_master.narrate_npc_arrival(npc, self.scenario.location or self.scenario.name)
            self._say("narration", "GM", arrival)
        self.chronicle_rag.add_entry(f"[Tura {self.game_state.current_turn}] Drużyna spotyka: {npc.label()}")
        self._npc_says(opening=True)

    def _npc_turn(self, table: TableRound) -> None:
        """NPC odzywa się w środku rundy (najczęściej, gdy ktoś się do niego zwrócił)."""
        npc = self.present_npc
        # Wiedzę NPC zdradza dopiero za zapłatę lub przysługę albo po udanym teście drużyny.
        reveal = table.check_success or bool(NPC_OFFER.search("\n".join(table.lines)))
        line = self._npc_says(table="\n".join(table.lines), mechanics="\n".join(table.mechanics), reveal=reveal)
        table.lines.append(f"- {npc.short_name} (postać niezależna): „{line}”")
        self._npc_replies += 1
        self._npc_revealed = self._npc_revealed or reveal

    def _maybe_npc_leaves(self) -> None:
        """NPC odchodzi, gdy straci cierpliwość albo gdy sprawa jest załatwiona (zdradził, co wie)."""
        if self.present_npc is None:
            return
        done = self._npc_revealed and self._npc_replies >= 2 and self.table_rng.random() < 0.5
        if self._npc_replies >= self._npc_patience or done:
            self._npc_leaves(self.table_rng.choice(NPC_LEAVES).format(name=self.present_npc.short_name))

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
        """Zagrożenie bieżącej sceny (GM może je zapowiadać, zanim system wprowadzi wrogów)."""
        if not self._scene_pending:
            return ""
        key, _ = self._scene_pending[0]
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
        """Jedna runda turowa - gracze w kolejności inicjatywy, potem wrogowie."""
        self.metrics.rounds += 1
        order = {name: i for i, name in enumerate(self._initiative)}
        fallen_before = sum(1 for n in self.game_state.active_npcs if n.hostile and not n.active and not n.status)
        for player_state in sorted(self.game_state.players, key=lambda p: order.get(p.name, len(order))):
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
            speak = self.table_rng.random() >= SILENT_COMBAT_TURN_CHANCE
            focus = self._combat_focus(player_agent)
            with self.log.waiting(f"{player_state.name} wybiera akcję…"):
                action = player_agent.decide_action(
                    situation=f"{situation}\n\n{self._player_status(player_state)}",
                    available_actions=[self._attack_option(), "Obrona",
                                       "Użyj przedmiotu ze swojego ekwipunku (nazwij go)",
                                       "Podaj przedmiot ze swojego ekwipunku towarzyszowi (nazwij przedmiot i komu; mikstura go leczy)",
                                       "Uciekaj"],
                    recent=self._party_lines,
                    absent=self._gone_npcs,
                    speak=speak or bool(focus),
                    focus=focus,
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
            if self._finisher_line is not None:
                name, move = self._finisher_line
                self._finisher_line = None
                self._remember_line(move)
                move_id = self.log.emit("action", move, speaker=name, turn=turn, finisher=True)
                self.broadcast_message({"turn": turn, "speaker": name, "type": "action", "content": move,
                                        "visible_to": ["all"], "event_id": move_id})

        self._recently_downed = [n for n in self._recently_downed if not (self._state(n) or PlayerState(name="")).active]
        if self.game_state.alive_enemies():
            fallen = sum(1 for n in self.game_state.active_npcs if n.hostile and not n.active and not n.status)
            self._check_morale(ally_fell=fallen > fallen_before)
        if self.game_state.alive_enemies():
            self._enemy_phase()

        # Następna tura
        self.game_state.next_turn()
        self._maybe_compress_journal()
        self._turn_rounds += 1
        self._encounter_rounds += 1
        self._maybe_leave_turn_based()

    def _check_morale(self, ally_fell: bool) -> None:
        """Wrogowie, którzy dostali mocno albo stracili towarzysza, mogą uciec albo się poddać."""
        turn = self.game_state.current_turn
        lines = morale_check(self.game_state, self.rng, self._morale_checked, ally_fell)
        if not lines:
            return
        self.log.emit("mechanics", speaker="Wrogowie", turn=turn, lines=lines)
        self.chronicle_rag.add_entry(f"[Tura {turn}] Mechanika: {' '.join(lines)}")
        for enemy in self.game_state.active_npcs:
            if enemy.hostile and enemy.status and not any(enemy.name in note for note in self._morale_notes):
                text = (f"{enemy.name} rzuca broń i pada na kolana - poddaje się." if enemy.status == "poddał się"
                        else f"{enemy.name} traci ducha walki i ucieka.")
                self._morale_notes.append(text)
                self._say("system", "System", text)
                self.chronicle_rag.add_entry(f"[Tura {turn}] {text}")

    def _combat_focus(self, agent: PlayerAgent) -> str:
        """Co w tej chwili najbardziej obchodzi postać: powalony towarzysz albo wróg, którego nienawidzi."""
        name = agent.persona["name"]
        down = [n for n in self._recently_downed if n != name and not (self._state(n) or PlayerState(name="")).active]
        if down:
            return (f"{down[0]} leży nieprzytomny! Podaj mu miksturę leczenia, jeśli ją masz, "
                    "albo stań nad nim i go osłoń.")
        enemies = " ".join(e.name.lower() for e in self.game_state.alive_enemies())
        for key, note in (agent.persona.get("triggers") or {}).items():
            if key != "loot" and key in enemies:
                return note
        return ""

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
        """
        Prowadzi grę do końca (porażka, cel przygody, odejście drużyny albo limit tur).
        Zwraca wynik: victory | partial | defeat | limit.
        """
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
        outcome = self.outcome()
        if outcome != "limit":
            self._epilogue(outcome)
        self.display_game_state(final=True)
        self.log.checkpoint()
        return outcome

    def _epilogue(self, outcome: str) -> None:
        """Epilog opowiedziany przez MG (co stało się z miejscem, ludźmi i bohaterami) - zamiast samego komunikatu."""
        facts = [{"victory": "Drużyna osiągnęła cel przygody.",
                  "partial": "Drużyna przetrwała, ale nie osiągnęła celu przygody.",
                  "defeat": "Cała drużyna padła nieprzytomna - przygoda skończyła się klęską."}[outcome]]
        if self._avoided:
            facts.append(f"Drużyna ominęła bez walki: {', '.join(self._avoided)}.")
        facts.append("Stan bohaterów: " + ", ".join(
            f"{p.name} ({'na nogach' if p.active else 'nieprzytomny'}, HP {p.hp}/{MAX_PLAYER_HP})"
            for p in self.game_state.players) + ".")
        endings = getattr(self.scenario, "endings", "") or ""
        if isinstance(endings, dict):
            endings = " ".join(f"{k}: {v}" for k, v in endings.items())
        with self.log.waiting("Mistrz Gry opowiada epilog…"):
            text = self.game_master.narrate_epilogue(
                self.scenario.name, self.scenario.goal, str(endings), " ".join(facts),
                self._cut_at_sentence(self._gm_history(), 1200),
            )
        if text:
            self._say("narration", "GM", text)
            self.chronicle_rag.add_entry(f"[GM]: {text}")

    def is_game_over(self) -> bool:
        """Sprawdza czy gra się skończyła porażką (wszyscy gracze nieprzytomni)."""
        return bool(self.game_state.players) and all(not player.active for player in self.game_state.players)

    def _has_goal_scene(self) -> bool:
        return any(scene.goal for scene in self.scenes)

    def is_victory(self) -> bool:
        """
        Zwycięstwo: drużyna wykonała cel finału (np. rozbiła kamień szeptów) i żyje. Scenariusz bez celu
        w scenach: wszystkie starcia rozstrzygnięte (pokonane, przepędzone albo ominięte).
        """
        if self.is_game_over():
            return False
        if self._has_goal_scene():
            return self._goal_done
        total = len(self.scenario.encounters)
        return total > 0 and self._encounters_resolved >= total and not self.game_state.alive_enemies()

    def is_finished(self) -> bool:
        return self.is_game_over() or self.is_victory() or self._adventure_over

    def outcome(self) -> str:
        if self.is_game_over():
            return "defeat"
        if self.is_victory():
            return "victory"
        return "partial" if self._adventure_over else "limit"

    def get_ending(self) -> str:
        """Zwraca zakończenie gry."""
        outcome = self.outcome()
        if outcome == "defeat":
            return "Wszyscy gracze polegli. Przygoda zakończona porażką."
        if outcome == "victory":
            if self._avoided:
                return "Cel osiągnięty, część zagrożeń drużyna ominęła sprytem. Przygoda zakończona sukcesem!"
            if self.metrics.encounters_won < self._encounters_resolved:
                return "Drużyna przetrwała wszystkie zagrożenia (część wrogów uciekła). Przygoda zakończona sukcesem!"
            return "Wszystkie zagrożenia pokonane. Przygoda zakończona sukcesem!"
        if outcome == "partial":
            return "Drużyna uszła z życiem, ale nie dokonała tego, po co przyszła. Połowiczny sukces."
        return "Limit tur wyczerpany - przygoda pozostała nieukończona."
