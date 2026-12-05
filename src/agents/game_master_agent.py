import re
import time
from collections import Counter

from src.game_state.combat import ActionIntent, heuristic_intent, parse_intent
from src.game_state.state_updater import StateUpdate, _load_json_object, parse_state_updates, strip_state_dump

GAME_MASTER_SYSTEM_PROMPT = """Jesteś bezlitosnym Mistrzem Gry. Twoim celem nie jest pomaganie graczowi, \
lecz sprawiedliwe, ale surowe egzekwowanie zasad świata. NPC są egoistyczni, świat jest niebezpieczny. \
Jeśli gracz popełni błąd, pozwól mu ponieść surowe konsekwencje, wliczając w to śmierć postaci.
NPC nie są Twoimi przyjaciółmi. Są przeszkodami. Walczą inteligentnie, uciekają, gdy przegrywają, \
i kłamią, jeśli to im pomoże.

ZAWSZE ODPOWIADAJ WYŁĄCZNIE PO POLSKU. Nie używaj języka angielskiego."""

ARBITER_PROMPT = """Jesteś arbitrem gry RPG. Na podstawie opisu zdarzenia ustal jego skutki dla KAŻDEJ z postaci graczy.

Postacie graczy:
{players}

Opis zdarzenia:
{narration}

Odpowiedz WYŁĄCZNIE jednym obiektem JSON, w którym kluczem jest imię postaci, a wartością obiekt z polami:
- "hp_change": liczba całkowita (ujemna = obrażenia, dodatnia = leczenie)
- "incapacitated": true tylko, gdy opis wprost mówi, że postać straciła przytomność lub zginęła, w przeciwnym razie false
- "items_gained": lista przedmiotów zdobytych przez postać
- "items_lost": lista przedmiotów straconych lub zużytych
ZASADA: hp_change różne od 0 ustawiaj tylko wtedy, gdy opis wprost podaje, że dana postać otrzymała obrażenia lub została uleczona. Groźba, zbliżający się wróg lub ostrzeżenie to hp_change = 0.

JSON:"""

INTENT_PROMPT = """Klasyfikujesz akcje graczy w grze RPG.

Gracz: {player}
Inni gracze (sojusznicy): {allies}
Wrogowie w scenie: {enemies}
Ekwipunek gracza: {inventory}

Akcja do sklasyfikowania: {action}

Odpowiedz WYŁĄCZNIE jednym obiektem JSON z polami:
- "type": jedna z wartości "attack" (atak fizyczny lub strzał), "defend" (obrona, unik, osłona), "use_item" (użycie przedmiotu z ekwipunku), "flee" (ucieczka), "check" (próba zbadania, przekonania, otwarcia, zakradnięcia się), "other" (rozmowa, ruch, obserwacja)
- "target": imię wroga lub sojusznika, którego dotyczy akcja, albo ""
- "item": nazwa użytego przedmiotu albo ""
- "dc": trudność dla "check" (10 łatwa, 15 umiarkowana, 20 trudna), w pozostałych przypadkach 12

JSON:"""

END_CONVERSATION_PROMPT = """Jesteś Mistrzem Gry. Poniżej fragment swobodnej rozmowy graczy.

{conversation}

Czy gracze zdecydowali się już na konkretne działanie, które wymaga rozstrzygnięcia mechaniką (walka, sprawdzenie, ruszenie w drogę)?
Odpowiedz jednym słowem: TAK albo NIE."""

ACTION_WORD_STEMS = (
    "atak", "walk", "walcz", "idź", "idz", "chodź", "otwór", "otwier", "przeszuk", "użyj", "używ",
    "ruszam", "ruszamy", "wchodz", "wejd", "zakrad", "skradam",
)
MIN_FREE_MESSAGES = 4     # krótsza rozmowa nie jest jeszcze rozmową
MAX_FREE_MESSAGES = 10    # dłuższą GM zawsze kończy


class GameMasterAgent:
    """
    Agent LLM wcielający się w rolę Mistrza Gry.
    Odpowiada za:
    - Prowadzenie fabuły i reagowanie na nieprzewidziane pomysły graczy.
    - Kontrolowanie dialogu i zarządzanie tempem rozgrywki.
    - Klasyfikowanie akcji graczy (rozstrzyga je kod, nie LLM).
    - Odgrywanie postaci pobocznych (NPC).
    """

    def __init__(self, llm, vibe: str = "zrównoważona", vibe_profile: str = ""):
        self.llm = llm
        self.vibe = vibe
        self.vibe_profile = vibe_profile
        self.system_prompt = self._build_system_prompt(vibe, vibe_profile)
        self.stats: Counter = Counter()      # liczniki do metryk (błędy parsowania, odfiltrowane stany)
        self.latencies: list[float] = []     # czasy odpowiedzi LLM w sekundach

    def _build_system_prompt(self, vibe: str, vibe_profile: str = "") -> str:
        vibe_instructions = {
            "chaotyczna": "Rozgrywka jest chaotyczna i nieprzewidywalna. Wprowadzaj losowe zdarzenia często.",
            "trudna": "Rozgrywka jest trudna i bezlitosna. Nie dawaj graczom taryfy ulgowej.",
            "spokojna": "Rozgrywka jest spokojna i narracyjna. Dawaj graczom czas na eksplorację.",
            "zrównoważona": "Rozgrywka jest zrównoważona między akcją a narracją.",
        }
        vibe_text = vibe_instructions.get(vibe, vibe_instructions["zrównoważona"])
        profile = f" Cechy tego stylu: {vibe_profile}." if vibe_profile else ""
        return f"{GAME_MASTER_SYSTEM_PROMPT}\n\nStyl rozgrywki: {vibe_text}{profile}"

    def _complete(self, prompt: str) -> str:
        start = time.perf_counter()
        text = str(self.llm.complete(prompt))
        self.latencies.append(time.perf_counter() - start)
        return text

    def _clean(self, text: str) -> str:
        cleaned = strip_state_dump(text)
        if cleaned != re.sub(r"\n{3,}", "\n\n", text).strip():
            self.stats["state_dumps_stripped"] += 1
        return cleaned

    @staticmethod
    def _secret_block(secret_notes: str) -> str:
        if not secret_notes:
            return ""
        return f"Tajne notatki Mistrza Gry (nie zdradzaj ich graczom wprost): {secret_notes}\n\n"

    def narrate(self, situation: str, context: str = "", secret_notes: str = "") -> str:
        """Opisuje sytuację i prowadzi fabułę."""
        prompt = (
            f"{self.system_prompt}\n\n"
            f"{self._secret_block(secret_notes)}"
            f"Kontekst: {context}\n\n"
            f"Sytuacja: {situation}\n\n"
            "Opisz co się dzieje i co gracze widzą.\n"
            "OPISZ PO POLSKU."
        )
        return self._clean(self._complete(prompt))

    def react_to_player_action(
        self,
        action: str,
        game_state: str,
        player_name: str = "",
        persona: dict | None = None,
        rules: str = "",
        mechanics: str = "",
        secret_notes: str = "",
    ) -> str:
        """Reaguje na akcję gracza i dostosowuje fabułę (wynik mechaniki jest wiążący)."""
        who = ""
        if player_name:
            char_class = (persona or {}).get("class", "")
            who = (
                f"Akcję wykonuje gracz: {player_name}{f' ({char_class})' if char_class else ''}. "
                "Opisuj konsekwencje wyłącznie dla tej postaci i zwracaj się do niej po imieniu; "
                "pozostali gracze to odrębne postacie.\n\n"
            )
        rules_block = f"Zasady gry (z podręcznika): {rules}\n\n" if rules else ""
        mechanics_block = (
            "Wynik rozstrzygnięty przez system (wiążący - opisz go barwnie, ale nie zmieniaj wyniku rzutów, "
            f"trafień ani obrażeń i nie dodawaj nowych wrogów):\n{mechanics}\n\n"
            if mechanics else ""
        )
        prompt = (
            f"{self.system_prompt}\n\n"
            f"{self._secret_block(secret_notes)}"
            f"Stan gry (prowadzony przez system, jest wiążący): {game_state}\n\n"
            f"{rules_block}"
            f"{who}"
            f"Akcja gracza: {action}\n\n"
            f"{mechanics_block}"
            "Zareaguj na tę akcję jako Mistrz Gry. Opisz konsekwencje w 3-5 zdaniach. "
            "Nie rzucaj kośćmi i nie podawaj żadnych wyników rzutów ani liczb - robi to system. "
            "Nie opisuj ataków wrogów ani ich skutków, bo wrogowie działają osobno po turach graczy. "
            "Nie wypisuj stanu gry, słowników w nawiasach klamrowych ani liczby punktów zdrowia graczy - stanem zarządza system.\n"
            "ODPOWIEDZ PO POLSKU."
        )
        return self._clean(self._complete(prompt))

    def narrate_enemy_phase(self, mechanics: str, game_state: str) -> str:
        """Opisuje kontratak wrogów (wynik rzutów jest wiążący)."""
        prompt = (
            f"{self.system_prompt}\n\n"
            f"Stan gry (prowadzony przez system, jest wiążący): {game_state}\n\n"
            f"Wrogowie kontratakują. Wynik rozstrzygnięty przez system (wiążący):\n{mechanics}\n\n"
            "Opisz krótko (2-3 zdania) przebieg tego kontrataku, nie zmieniając wyniku rzutów ani obrażeń. "
            "Nie wypisuj stanu gry ani liczby punktów zdrowia.\n"
            "OPISZ PO POLSKU."
        )
        return self._clean(self._complete(prompt))

    def interpret_action(self, action: str, player, state) -> ActionIntent:
        """Klasyfikuje akcję gracza (typ, cel, przedmiot); przy nieczytelnej odpowiedzi LLM używa heurystyki."""
        allies = ", ".join(p.name for p in state.players if p is not player) or "brak"
        enemies = ", ".join(e.name for e in state.alive_enemies()) or "brak"
        prompt = INTENT_PROMPT.format(
            player=player.name,
            allies=allies,
            enemies=enemies,
            inventory=", ".join(player.inventory) or "pusty",
            action=action[:600],
        )
        intent = parse_intent(self._complete(prompt))
        if intent is None:
            self.stats["intent_parse_failures"] += 1
            return heuristic_intent(action)
        return intent

    def extract_state_updates(self, narration: str, players: list) -> dict[str, StateUpdate]:
        """Ustala skutki zdarzenia (HP, przedmioty) dla wszystkich aktywnych graczy na podstawie narracji GM."""
        if not players:
            return {}
        listing = "\n".join(
            f"- {p.name}: HP {p.hp}/100, ekwipunek: {', '.join(p.inventory) or 'pusty'}" for p in players
        )
        prompt = ARBITER_PROMPT.format(players=listing, narration=narration[:1500])
        raw = self._complete(prompt)
        if not _load_json_object(raw):
            self.stats["arbiter_parse_failures"] += 1
        return parse_state_updates(raw, [p.name for p in players])

    def play_npc(self, npc_name: str, npc_description: str, player_input: str) -> str:
        """Odgrywa postać NPC w odpowiedzi na gracza."""
        prompt = (
            f"{self.system_prompt}\n\n"
            f"Wciel się w NPC: {npc_name}. Opis: {npc_description}\n\n"
            f"Gracz mówi: {player_input}\n\n"
            f"Odpowiedz jako {npc_name}.\n"
            "ODPOWIEDZ PO POLSKU."
        )
        return self._complete(prompt)

    def should_end_free_conversation(self, message_history: list) -> bool:
        """
        Decyduje, czy zakończyć rozmowę swobodną. Heurystyka (słowa o działaniu) tylko zgłasza kandydata,
        a decyzję potwierdza LLM; zbyt krótkiej rozmowy nie kończymy, a zbyt długą kończymy zawsze.
        """
        if len(message_history) > MAX_FREE_MESSAGES:
            return True
        if len(message_history) < MIN_FREE_MESSAGES:
            return False

        recent = " ".join(msg.get("content", "") for msg in message_history[-3:])
        words = re.findall(r"\w+", recent.lower())
        if not any(w.startswith(stem) for w in words for stem in ACTION_WORD_STEMS):
            return False

        conversation = "\n".join(f"{m.get('speaker', '?')}: {m.get('content', '')}" for m in message_history[-6:])
        verdict = self._complete(END_CONVERSATION_PROMPT.format(conversation=conversation[-1500:])).strip().upper()
        return not verdict.startswith("NIE")
