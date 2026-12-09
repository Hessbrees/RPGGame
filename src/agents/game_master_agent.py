import re
import time
from collections import Counter

from src.game_state.combat import ActionIntent, heuristic_intent, parse_intent
from src.game_state.game_state import player_condition
from src.game_state.state_updater import StateUpdate, _load_json_object, parse_state_updates, strip_state_dump

from .text_utils import (
    TABLE_PARTS,
    clip_words, drop_dangling_tags, drop_lines_for, drop_repeated_sentences, drop_table_echo, is_repeat, repeated_share, strip_artifacts, strip_foreign, wrong_language,
)

GAME_MASTER_SYSTEM_PROMPT = """Jesteś bezlitosnym Mistrzem Gry. Twoim celem nie jest pomaganie graczowi, \
lecz sprawiedliwe, ale surowe egzekwowanie zasad świata. NPC są egoistyczni, świat jest niebezpieczny. \
Jeśli gracz popełni błąd, pozwól mu ponieść surowe konsekwencje, wliczając w to śmierć postaci.
NPC i potwory dbają tylko o siebie i są przeszkodami dla drużyny. Walczą inteligentnie, uciekają, \
gdy przegrywają, i kłamią, jeśli to im pomoże.
Bohaterowie graczy to zgrana drużyna, która sobie ufa - nie podważaj ich przyjaźni i nie oceniaj, \
czy akcja pasuje do postaci; opisuj, co dzieje się w świecie.

ZAWSZE ODPOWIADAJ WYŁĄCZNIE PO POLSKU. Nie używaj języka angielskiego."""

NPC_PROMPT = """Grasz postać niezależną (NPC) w sesji RPG. Nie jesteś Mistrzem Gry ani narratorem - \
mówisz WYŁĄCZNIE jako ta jedna postać.

Postać: {name}{role}
{card}

Miejsce: {location}. Drużyna graczy: {party}.
Co się ostatnio działo:
{history}

{now}
{mechanics}
Odpowiedz jako {name}: {length}, w pierwszej osobie i w stylu mowy tej postaci. Możesz dodać krótki gest w *gwiazdkach*.
Postać ma własne interesy i ostry charakter: nie pomaga za darmo, targuje się, kpi, grozi, kłamie albo się obraża, \
jeśli to do niej pasuje. Nie bądź uprzejmy ani pomocny na siłę i nie dziękuj drużynie.
To, co postać wie, zdradza tylko za zapłatę, przysługę, pod groźbą albo po udanym teście drużyny - i nawet wtedy \
jako trop, nie wykład. Sekretu nie zdradza nigdy.
Nie opisuj działań graczy, wrogów ani otoczenia. Nie pisz imienia postaci przed wypowiedzią.
ODPOWIEDZ PO POLSKU."""
# Limit słów jednej wypowiedzi NPC.
NPC_MAX_WORDS = 35
NPC_REPEAT_NOTE = ("\nUWAGA: poprzednia wersja powtarzała słowa, które już padły (Twoje albo drużyny). "
                   "Odpowiedz czymś NOWYM, własnymi słowami postaci - zareaguj na to, co drużyna właśnie zrobiła.")
# Limity narracji GM (pełne zdania). U prawdziwego MG (CRD3) średnia wypowiedź ma 24 słowa, 90. percentyl 60.
MAX_COMBAT_NARRATION_WORDS = 60
MAX_TABLE_NARRATION_WORDS = 90

PARTY_HEADER = "\n\nDrużyna graczy:"
# Ile ostatnich odpowiedzi GM sprawdzamy pod kątem powtórzeń.
RECENT_REPLIES = 4
REPEAT_NOTE = ("\nUWAGA: poprzednia wersja Twojej odpowiedzi powtarzała wcześniejsze opisy prawie słowo w słowo. "
               "Napisz ją od nowa innymi słowami i wnieś coś NOWEGO.")
LANGUAGE_NOTE = ("\nUWAGA: poprzednia wersja Twojej odpowiedzi nie była po polsku. Napisz ją WYŁĄCZNIE po polsku - "
                 "bez angielskich i chińskich słów.")
# Linie, w których model przepisuje fragmenty promptu zamiast narracji (qwen2.5, mistral).
PROMPT_ECHO = re.compile(
    r"^\s*[*_#>-]*\s*(Wynik rozstrzygnięty|W skrócie\s*:|Co się stało \(|Sytuacja\s*:|Stan gry|Kontekst\s*:|"
    r"Zakończ opis|Konsekwencje porażki|Co się dzieje i co widzą|Narracja\s*(\(|:)|Akcja gracza\s*:|"
    r"Tajne notatki|Zasady gry|Na scenie walczą TYLKO|ODPOWIEDZ PO POLSKU|OPISZ PO POLSKU|"
    r"[A-ZŁŚŻ]\w+: (sprawdzenie|test) k20|\w+ atakuje: .*k20=).*$",
    re.IGNORECASE | re.MULTILINE,
)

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
- "type": jedna z wartości "attack" (atak fizyczny lub strzał), "defend" (obrona, unik, osłona), "use_item" (użycie przedmiotu z ekwipunku), "give" (podanie lub przekazanie przedmiotu sojusznikowi), "flee" (ucieczka), "check" (próba zbadania, przekonania, otwarcia, zakradnięcia się), "other" (rozmowa, ruch, obserwacja)
- "target": imię wroga lub sojusznika, którego dotyczy akcja (komu gracz coś podaje, kogo leczy), albo ""
- "item": nazwa użytego przedmiotu albo ""
- "dc": trudność dla "check" (10 łatwa, 15 umiarkowana, 20 trudna), w pozostałych przypadkach 12

JSON:"""

TABLE_PROMPT = """{system}

{secret}Scena: {location}. Cel drużyny: {goal}.
{aftermath}{threat}
Dotychczasowy przebieg:
{history}

W tej rundzie gracze:
{turns}
{mechanics}
Odpowiedz drużynie jako Mistrz Gry w 2-4 zdaniach:
1. Odpowiedz na pytania graczy tym, co ich postacie widzą, słyszą lub wiedzą (tajne notatki zdradzaj tylko jako tropy).
2. Opisz skutki ich czynności (wyniki rzutów są wiążące: sukces daje trop, porażka - kłopot albo nic).
3. Dodaj jeden NOWY konkretny szczegół, który popycha historię naprzód (ślad, dźwięk, postać, zmiana w otoczeniu).
   Postać, którą wprowadzasz, ma wyrazisty charakter i własny interes - nie jest życzliwym pomocnikiem drużyny.
Zwracaj się do postaci po imieniu. Nie powtarzaj słów graczy i nie pisz kwestii za nich ani za postacie niezależne -
oni mówią sami. Nie wprowadzaj wrogów do walki - zrobi to system.
Nie podawaj liczb ani wyników rzutów.{pacing}
Na końcu dodaj osobną linię: DALEJ: ROZMOWA (drużyna jeszcze bada i się naradza) albo DALEJ: STARCIE (drużyna rusza naprzód lub prowokuje zagrożenie i zaraz dojdzie do walki).
ODPOWIEDZ PO POLSKU."""

# "DALEJ: ..." w osobnej linii albo dopisane na końcu akapitu (llama3 robi jedno i drugie).
NEXT_SCENE = re.compile(
    r"(?:^|(?<=[\s.!?\"'„”*_(]))[*_>#-]*DALEJ[\s*_]*:[\s*_]*(?P<value>\w+)[^\n]*", re.IGNORECASE | re.MULTILINE
)

ATTACK_LINE = re.compile(r"^(?P<who>.+?) atakuje: (?P<target>[^(:]+?)\s*[(:]")
HP_AFTER = re.compile(r"HP \d+ -> (?P<after>\d+)")
NO_MECHANICS_VERDICT = ("BRAK SKUTKU MECHANICZNEGO - stan postaci i wrogów się nie zmienia: nie opisuj leczenia, "
                        "nowych ran, ucieczki ani pokonania wrogów.")


def _line_verdict(line: str) -> str:
    low = line.lower()
    attack = ATTACK_LINE.match(line)
    hp_after = HP_AFTER.search(line)
    if attack and "atakuje:" in low:
        target = attack.group("target").strip()
        if " pada" in low:
            return f"AKCJA UDANA - {target} pokonany, pada i już nie walczy."
        if "trafienie" in low:
            left = f" (zostało mu {hp_after.group('after')} HP)" if hp_after else ""
            return (f"AKCJA UDANA - cios trafił, {target} jest ranny, ale ŻYJE i walczy dalej{left}. "
                    "Nie pisz, że zginął.")
        if "pudło" in low:
            return f"AKCJA NIEUDANA - cios chybił, {target} jest nietknięty."
    if "sojusznika" in low and "odrzuca" in low:
        return "AKCJA ODRZUCONA - nic się nie dzieje."
    if "nie ma przedmiotu" in low:
        return "AKCJA BEZ SKUTKU - postać nie ma tego przedmiotu, nic się nie zmienia."
    if "pełne zdrowie" in low:
        return "AKCJA BEZ SKUTKU - nikt nie potrzebował leczenia, przedmiot nie został zużyty."
    if "przekazuje" in low:
        return "AKCJA UDANA - przedmiot zmienił właściciela (nic poza tym się nie dzieje)."
    if "używa:" in low and hp_after:
        return "AKCJA UDANA - przedmiot zadziałał, rany się zasklepiają (tylko tej jednej postaci)."
    if "postawę obronną" in low:
        return "AKCJA UDANA - postać się osłania i trudniej ją trafić; nikogo nie rani."
    if "próbuje uciec" in low:
        return ("UCIECZKA UDANA - wrogowie nie dosięgną postaci w tej rundzie." if "udana" in low and "nieudana" not in low
                else "UCIECZKA NIEUDANA - postać wciąż jest w zasięgu wrogów.")
    if "sprawdzenie" in low or "test" in low:
        if "sukces" in low:
            return ("TEST UDANY - postać zyskuje drobną przewagę albo informację, ale nie rani wrogów, "
                    "nie leczy i nikogo nie przegania.")
        if "porażka" in low:
            return "TEST NIEUDANY - nic nie zyskuje."
    if "nie może dosięgnąć" in low:
        return line.strip()
    return ""


def mechanics_verdict(mechanics: str) -> str:
    """Proste podsumowanie wyniku dla GM (małe modele mylą trafienie z pudłem, czytając same rzuty)."""
    verdicts = [_line_verdict(line) for line in mechanics.splitlines() if line.strip()]
    return " ".join(v for v in verdicts if v)


def enemy_verdict(line: str) -> str:
    """Wynik ataku wroga zdaniem, którego nie da się odczytać odwrotnie (pudło opisywane jako trafienie)."""
    attack = ATTACK_LINE.match(line)
    if not attack:
        return line.strip()
    enemy, target = attack.group("who").strip(), attack.group("target").strip()
    if "pudło" in line.lower():
        return f"{enemy} atakuje {target} i CHYBIA - {target} nie odnosi żadnej rany."
    hp_after = HP_AFTER.search(line)
    after = int(hp_after.group("after")) if hp_after else None
    state = f" - {target} jest teraz: {player_condition(after, after > 0)}" if after is not None else ""
    crit = " bardzo mocno" if "krytyczne" in line.lower() else ""
    return f"{enemy} TRAFIA{crit} {target}{state}."


def split_next_scene(text: str) -> tuple[str, bool]:
    """Oddziela linię 'DALEJ: ROZMOWA|STARCIE' od narracji. Zwraca (narracja, czy_starcie)."""
    matches = list(NEXT_SCENE.finditer(text))
    if not matches:
        return text.strip(), False
    wants_combat = matches[-1].group("value").upper().startswith(("STARCI", "WALK"))
    cleaned = "\n".join(line.rstrip() for line in NEXT_SCENE.sub("", text).splitlines())
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip(), wants_combat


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
        self.party = ""
        self.stats: Counter = Counter()      # liczniki do metryk (błędy parsowania, odfiltrowane stany)
        self.latencies: list[float] = []     # czasy odpowiedzi LLM w sekundach
        self.recent_replies: list[str] = []  # ostatnie narracje (filtr powtórzeń)
        self.npc_lines: dict[str, list[str]] = {}   # kwestie każdego NPC (filtr powtórzeń)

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

    def set_party(self, party: str) -> None:
        """
        Drużyna graczy na stałe w prompcie systemowym (imię, klasa, płeć). Bez płci qwen2.5 pisał
        o Theronie "jej miecz", a o Arinie "kiwnęła głową".
        """
        base = self.system_prompt.split(PARTY_HEADER)[0]
        self.party = party
        self.system_prompt = (f"{base}{PARTY_HEADER} {party}. Pisz o każdym bohaterze zgodnie z jego płcią "
                              "(mężczyzna: on, jego, zrobił).") if party else base

    def _complete(self, prompt: str) -> str:
        start = time.perf_counter()
        try:
            text = str(self.llm.complete(prompt))
        except Exception as exc:
            # Pojedyncze zawieszenie modelu (przekroczony czas zapytania) nie przerywa całej sesji.
            if "timeout" not in type(exc).__name__.lower():
                raise
            self.stats["llm_timeouts"] += 1
            text = str(self.llm.complete(prompt))
        self.latencies.append(time.perf_counter() - start)
        return text

    def _clean(self, text: str) -> str:
        cleaned = strip_state_dump(strip_artifacts(text))
        if cleaned != re.sub(r"\n{3,}", "\n\n", text).strip():
            self.stats["state_dumps_stripped"] += 1
        echo_free = PROMPT_ECHO.sub("", cleaned)
        if echo_free != cleaned:
            self.stats["prompt_echo_stripped"] += 1
            cleaned = re.sub(r"\n{3,}", "\n\n", echo_free).strip() or cleaned
        # GM czasem naśladuje format graczy ("AKCJA: Co dalej?") - w narracji etykieta jest zbędna.
        return re.sub(r"[*_]*AKCJA[*_]*\s*:\s*", "", cleaned, flags=re.IGNORECASE).strip()

    def _fresh(self, prompt: str, split: bool = False, max_words: int = 0, table: str = "",
               speakers: list[str] | None = None) -> tuple[str, bool]:
        """
        Narracja bez powtórek: gdy odpowiedź jest prawie kopią którejś z ostatnich, model dostaje jedną
        ponowną próbę; zdania powtórzone słowo w słowo są usuwane. Z `max_words` narracja jest skracana
        do pełnych zdań (modele ignorowały "2-3 zdania" i pisały po 200 słów, wkładając kwestie w usta graczom).
        Zwraca (narracja, czy_GM_chce_starcia).
        """
        def ask(text: str) -> tuple[str, bool]:
            cleaned = self._clean(self._complete(text))
            return split_next_scene(cleaned) if split else (cleaned, False)

        narration, combat = ask(prompt)
        if wrong_language(narration):
            # llama3 potrafi przejść na angielski, qwen2.5 wtrąca chińskie zdania.
            self.stats["language_retries"] += 1
            narration, combat = ask(prompt + LANGUAGE_NOTE)
            if wrong_language(narration):
                self.stats["language_failures"] += 1
                narration = strip_foreign(narration)
        if (is_repeat(narration, self.recent_replies, threshold=0.6)
                or repeated_share(narration, self.recent_replies) >= 0.3):
            # Wycinanie wielu zdań zostawiało poszarpany tekst - lepiej napisać odpowiedź od nowa.
            self.stats["repeat_retries"] += 1
            narration, combat = ask(prompt + REPEAT_NOTE)
        deduped = drop_repeated_sentences(narration, self.recent_replies)
        if deduped != narration:
            self.stats["repeated_sentences_dropped"] += 1
        if table or speakers:
            # GM przepisywał całą rundę ("Arin: „…” (robi: …)") zamiast opisać skutki i dopisywał bohaterom
            # nowe kwestie ("Arin, z surową miną, pyta: „…”") - gracze i NPC mówią sami, więc te zdania usuwamy.
            # Po wyciętym cytacie zostawały same wtrącenia ("zauważyła Lyra.") - też znikają.
            echo_free = drop_lines_for(drop_table_echo(deduped, table) if table else deduped, speakers or [])
            echo_free = drop_dangling_tags(echo_free)
            if echo_free != deduped:
                self.stats["table_echo_stripped"] += 1
                deduped = echo_free
        if max_words and len(deduped.split()) > max_words:
            self.stats["narration_clipped"] += 1
            deduped = clip_words(deduped, max_words)
        self.recent_replies = (self.recent_replies + [deduped])[-RECENT_REPLIES:]
        return deduped, combat

    @staticmethod
    def _enemies_block(enemies: list[str] | None) -> str:
        """Kto naprawdę jest na scenie (GM bez tego dopisuje hordy, sługi i posiłki)."""
        if enemies is None:
            return ""
        if not enemies:
            return ("W pobliżu nie ma już żadnych wrogów - walka jest skończona. Nie wprowadzaj nowych wrogów, "
                    "hord, sług ani posiłków.\n\n")
        return (f"Na scenie walczą TYLKO ci wrogowie: {'; '.join(enemies)}. Nie ma tu innych istot - "
                "nie dodawaj wrogów, sług ani posiłków.\n\n")

    @staticmethod
    def _secret_block(secret_notes: str) -> str:
        if not secret_notes:
            return ""
        return (f"Tajne notatki Mistrza Gry (nie zdradzaj ich graczom wprost): {secret_notes}\n"
                "Zdradzaj najwyżej jeden drobny trop naraz (ślad, dźwięk, zapach) - nigdy całego planu i nigdy "
                "istot ani miejsc, których drużyna jeszcze nie spotkała.\n\n")

    def narrate(self, situation: str, context: str = "", secret_notes: str = "", party: str = "") -> str:
        """Opisuje sytuację i prowadzi fabułę. `party` to drużyna (qwen bez niej wymyślał bohaterom imiona)."""
        who = (f"Drużyna graczy: {party}. Zwracaj się do nich dokładnie tymi imionami, nie wymyślaj innych bohaterów.\n\n"
               if party else "")
        prompt = (
            f"{self.system_prompt}\n\n"
            f"{self._secret_block(secret_notes)}"
            f"Kontekst (wiedza Mistrza Gry - nie przepisuj go): {context}\n\n"
            f"{who}"
            f"Sytuacja: {situation}\n\n"
            "Opisz w 4-6 zdaniach, co się dzieje i co gracze widzą. Nie zdradzaj tajemnic świata - "
            "pokaż tylko to, co bohaterowie mogą zobaczyć i usłyszeć. Nie wprowadzaj jeszcze wrogów do walki.\n"
            "OPISZ PO POLSKU."
        )
        return self._fresh(prompt)[0]

    def react_to_player_action(
        self,
        action: str,
        game_state: str,
        player_name: str = "",
        persona: dict | None = None,
        rules: str = "",
        mechanics: str = "",
        secret_notes: str = "",
        enemies: list[str] | None = None,
    ) -> str:
        """
        Reaguje na akcję gracza i dostosowuje fabułę (wynik mechaniki jest wiążący).
        `enemies` to wrogowie, którzy naprawdę są na scenie (pusta lista = walka skończona).
        Tajnych notatek w walce nie przekazujemy - mały model zdradza je wprost.
        """
        who = ""
        if player_name:
            char_class = (persona or {}).get("class", "")
            who = (
                f"Akcję wykonuje gracz: {player_name}{f' ({char_class})' if char_class else ''}. "
                "Opisuj konsekwencje wyłącznie dla tej postaci i zwracaj się do niej po imieniu; "
                "pozostali gracze to odrębne postacie.\n\n"
            )
        rules_block = f"Zasady gry (z podręcznika): {rules}\n\n" if rules else ""
        verdict = mechanics_verdict(mechanics) if mechanics else NO_MECHANICS_VERDICT
        mechanics_block = (
            "Wynik rozstrzygnięty przez system (wiążący - opisz go barwnie, ale nie zmieniaj wyniku rzutów, "
            f"trafień ani obrażeń i nie dodawaj nowych wrogów):\n{mechanics}\n"
            if mechanics else ""
        )
        if verdict:
            mechanics_block += f"W skrócie: {verdict} Twoja narracja musi to oddać.\n\n"
        prompt = (
            f"{self.system_prompt}\n\n"
            f"{self._secret_block(secret_notes)}"
            f"Stan gry (prowadzony przez system, jest wiążący): {game_state}\n\n"
            f"{self._enemies_block(enemies)}"
            f"{rules_block}"
            f"{who}"
            f"Akcja gracza: {action}\n\n"
            f"{mechanics_block}"
            "Zareaguj na tę akcję jako Mistrz Gry. Opisz konsekwencje w 2-3 krótkich zdaniach - w walce liczy się tempo. "
            "Nie powtarzaj słów gracza - opisz, co dzieje się w świecie. "
            "Nie rzucaj kośćmi i nie podawaj żadnych wyników rzutów ani liczb - robi to system. "
            "Nie opisuj ataków wrogów ani ich skutków, bo wrogowie działają osobno po turach graczy. "
            "Nie wypisuj stanu gry, słowników w nawiasach klamrowych ani liczby punktów zdrowia graczy - stanem zarządza system. "
            "Bohaterowie opisani jako przytomni stoją i walczą - nie opisuj ich jako leżących ani nieprzytomnych.\n"
            "ODPOWIEDZ PO POLSKU."
        )
        return self._fresh(prompt, max_words=MAX_COMBAT_NARRATION_WORDS, speakers=self._party_names())[0]

    def _party_names(self) -> list[str]:
        """Imiona bohaterów z opisu drużyny ("Arin (złodziej), Theron (wojownik)")."""
        return re.findall(r"([^\W\d_]+) \(", self.party)

    def narrate_enemy_phase(self, mechanics: str, game_state: str, enemies: list[str] | None = None) -> str:
        """Opisuje kontratak wrogów (wynik rzutów jest wiążący, a każde pudło i trafienie dostaje werdykt słowny)."""
        verdicts = "\n".join(f"- {enemy_verdict(line)}" for line in mechanics.splitlines() if line.strip())
        who = f"Wrogowie i ich sposób walki: {'; '.join(enemies)}.\n" if enemies else ""
        prompt = (
            f"{self.system_prompt}\n\n"
            f"Stan gry (prowadzony przez system, jest wiążący): {game_state}\n\n"
            f"{who}"
            f"Wrogowie kontratakują. Wynik rozstrzygnięty przez system (wiążący):\n{mechanics}\n\n"
            f"Co się stało (opisz dokładnie to):\n{verdicts}\n\n"
            "Opisz krótko (2-3 zdania) przebieg tego kontrataku. Gdy wróg CHYBIA, jego cios nie dosięga celu; "
            "gdy TRAFIA, bohater jest ranny, ale przytomny, jeśli tak podano. Wrogowie walczą tylko tak, jak podano wyżej. "
            "Nie dodawaj innych wrogów. Nie wypisuj stanu gry ani liczby punktów zdrowia.\n"
            "OPISZ PO POLSKU."
        )
        return self._fresh(prompt, max_words=MAX_COMBAT_NARRATION_WORDS, speakers=self._party_names())[0]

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

    def play_npc(self, npc, table: str = "", history: str = "", location: str = "",
                 mechanics: str = "", opening: bool = False, reveal: bool = False) -> str:
        """
        Odgrywa postać niezależną (`npc` to NpcProfile): wejście na scenę (`opening`) albo odpowiedź na to,
        co właśnie powiedziała i zrobiła drużyna. Wyniki testów graczy (np. zastraszenia) są wiążące.
        Wiedzę postaci model dostaje tylko z `reveal` (drużyna zapłaciła, coś obiecała albo przeszła test).
        NPC nie trafia do filtra powtórzeń narracji GM - to osobny głos przy stole.
        """
        if opening:
            now = ("Postać właśnie pojawia się na drodze drużyny i zaczepia ich pierwsza - w swoim stylu, "
                   "zgodnie z tym, czego chce.")
            length = "1-2 krótkie zdania"
        else:
            now = f"Drużyna właśnie powiedziała i zrobiła:\n{table or '(milczy)'}"
            length = "jedno, najwyżej dwa krótkie zdania"
        prompt = NPC_PROMPT.format(
            name=npc.name,
            role=f" ({npc.role})" if npc.role else "",
            card=npc.card(reveal=reveal and not opening),
            location=location or "nieznane miejsce",
            party=self.party or "poszukiwacze przygód",
            history=history or "(początek spotkania)",
            now=now,
            mechanics=(f"Wyniki testów drużyny (wiążące - udany test działa na postać, nieudany nie):\n{mechanics}\n"
                       if mechanics else ""),
            length=length,
        )
        def ask(note: str = "") -> str:
            text = self._clean(self._complete(prompt + note))
            if wrong_language(text):
                self.stats["language_retries"] += 1
                text = self._clean(self._complete(prompt + note + LANGUAGE_NOTE))
                if wrong_language(text):
                    text = strip_foreign(text)
            # Modele dopisują "Maru:" przed kwestią i biorą ją w cudzysłów.
            for prefix in {npc.name, npc.short_name}:
                text = re.sub(rf"^\s*[*_]*{re.escape(prefix)}[*_]*\s*:\s*", "", text)
            return clip_words(text.strip().strip('"„”'), NPC_MAX_WORDS)

        text = ask()
        # NPC powtarzał własną zaczepkę albo przejmował kwestię gracza ("Słabe szepty, słabe ataki").
        avoid = self.npc_lines.get(npc.name, [])[-3:] + [p for g in TABLE_PARTS.findall(table) for p in g if p]
        if drop_table_echo(text, table) != text or is_repeat(text, avoid, threshold=0.7):
            self.stats["npc_repeat_retries"] += 1
            text = ask(NPC_REPEAT_NOTE)
        self.npc_lines.setdefault(npc.name, []).append(text)
        return text

    def respond_to_table(
        self,
        turns: str,
        history: str,
        location: str = "",
        goal: str = "",
        mechanics: str = "",
        threat: str = "",
        secret_notes: str = "",
        final_beat: bool = False,
        aftermath: str = "",
        npc: str = "",
        gone: list[str] | None = None,
    ) -> tuple[str, bool]:
        """
        Odpowiedź Mistrza Gry w rozmowie swobodnej: odpowiada na pytania, opisuje skutki czynności
        i wprowadza nowy szczegół. `aftermath` mówi, jak skończyło się poprzednie starcie
        (np. że wilk uciekł - inaczej rozmowa toczy się tak, jakby nadal stał obok).
        `npc` to postać niezależna obecna w scenie - mówi sama za siebie, GM nie wkłada jej słów w usta.
        `gone` to postacie niezależne, które już odeszły (GM przywracał je do sceny i dawał im nowe kwestie).
        Zwraca (narracja, czy_GM_proponuje_starcie).
        """
        pacing = ("\nTo ostatnia chwila spokoju: zakończ opis wyraźną zapowiedzią zbliżającego się zagrożenia."
                  if final_beat else "")
        if npc:
            pacing += (f"\nW scenie jest postać niezależna: {npc}. Ona już odpowiedziała drużynie sama - "
                       "nie powtarzaj jej słów i nie mów za nią; najwyżej opisz jej gest albo reakcję otoczenia.")
        if gone:
            pacing += (f"\nTe postacie już odeszły i nie ma ich w scenie: {', '.join(gone)}. Nie opisuj ich, "
                       "nie dawaj im głosu; gdy gracze się do nich zwracają, nikt nie odpowiada.")
        prompt = TABLE_PROMPT.format(
            system=self.system_prompt,
            secret=self._secret_block(secret_notes),
            location=location or "nieznane miejsce",
            goal=goal or "przetrwać",
            aftermath=f"Jak skończyło się ostatnie starcie (wiążące): {aftermath}\n" if aftermath else "",
            threat=(f"Nadchodzące zagrożenie (jedyne, jakie możesz zapowiadać; jeszcze nie atakuje): {threat}. "
                    "Nie wymyślaj innych potworów, a błędnych domysłów graczy o tym, co ich czeka, nie potwierdzaj.\n"
                    if threat else "Żadne nowe zagrożenie nie nadchodzi - nie wymyślaj potworów.\n"),
            history=history or "(początek sesji)",
            turns=turns,
            mechanics=f"\nWyniki rzutów (wiążące):\n{mechanics}\n" if mechanics else "",
            pacing=pacing,
        )
        speakers = self._party_names() + npc.split("–")[0].split() + list(gone or [])
        return self._fresh(prompt, split=True, max_words=MAX_TABLE_NARRATION_WORDS, table=turns, speakers=speakers)

    def narrate_encounter(self, enemies: list[str], game_state: str, secret_notes: str = "",
                          details: list[str] | None = None) -> str:
        """Opisuje pojawienie się wrogów, których wprowadził system (tylko ci wrogowie, bez wymyślonych)."""
        looks = f"Jak walczą: {'; '.join(details)}.\n" if details else ""
        prompt = (
            f"{self.system_prompt}\n\n"
            f"{self._secret_block(secret_notes)}"
            f"Stan gry (prowadzony przez system, jest wiążący): {game_state}\n\n"
            f"Na scenę wkraczają dokładnie ci wrogowie: {', '.join(enemies)}.\n"
            f"{looks}"
            "Opisz w 2-3 zdaniach, jak się pojawiają i jak wyglądają. Używaj dokładnie tych nazw. "
            "Nie dodawaj innych istot, nie opisuj jeszcze ataków ani obrażeń.\n"
            "OPISZ PO POLSKU."
        )
        return self._fresh(prompt)[0]
