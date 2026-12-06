import re
from dataclasses import dataclass

from .text_utils import is_repeat, strip_artifacts, strip_foreign, wrong_language

PLAYER_SYSTEM_PROMPT = """Wcielasz się w postać gracza w sesji RPG. \
Interpretujesz swoją personę, analizujesz sytuację i narrujesz swoje działania w pierwszej osobie. \
Reagujesz na otoczenie zgodnie z charakterem swojej postaci. \
Pozostali gracze są Twoimi sojusznikami - nigdy ich nie atakujesz ani im nie szkodzisz. \
Używasz tylko przedmiotów, które masz w ekwipunku.

ZAWSZE ODPOWIADAJ WYŁĄCZNIE PO POLSKU. Nie używaj języka angielskiego."""

FREE_TURN_INSTRUCTIONS = """Teraz Twoja kolej przy stole. Zachowuj się jak gracz na prawdziwej sesji RPG:
- odezwij się do towarzysza po imieniu albo odpowiedz na to, co powiedział;
- odnieś się do ostatniej odpowiedzi Mistrza Gry (nowe tropy, odpowiedzi na pytania);
- wnieś coś nowego: pomysł, plan, decyzję albo wątpliwość; nie powtarzaj swoich poprzednich słów;
- jeśli coś robisz, opisz jedną krótką, konkretną czynność wynikającą z tego, co właśnie się dzieje;
  nie powtarzaj czynności, którą już wykonałeś - idź dalej za tropem;
- jeśli czegoś nie wiesz o świecie, zapytaj Mistrza Gry - własnymi słowami, nie powtarzaj pytania towarzysza.

Odpowiedz DOKŁADNIE w trzech liniach:
MÓWIĘ: <1-2 zdania, które Twoja postać mówi na głos>
ROBIĘ: <kilka słów: co robisz, albo ->
PYTAM MG: <jedno krótkie pytanie do Mistrza Gry o świat, albo ->"""

# Etykieta może stać na początku linii albo w jej środku (model czasem dopisuje "ROBIĘ:" po wypowiedzi).
# Litera po rdzeniu bywa uszkodzona ("ROBI�ę", "ROBIĖ"), więc dopuszczamy 1-2 dowolne znaki poza spacją i ":".
FIELD_LABEL = re.compile(
    r"(?:^|(?<=[\s\"'„”*_.!?]))[*_]*(?P<label>M[^\s:]{1,2}WI[^\s:]{1,2}|ROBI[^\s:]{1,2}|"
    r"PYTA(?:M|NIE)?(?:\s+(?:DO\s+)?(?:MG|GM|MISTRZA(?:\s+GRY)?))?)[\s*_]*:[\s*_]*",
    re.IGNORECASE | re.MULTILINE,
)
LANGUAGE_NOTE = "\nUWAGA: poprzednia wersja nie była po polsku. Odpowiedz WYŁĄCZNIE po polsku."
MESSAGE_PARTS = re.compile(r"„([^”]+)”|\((?:robi|pyta MG): ([^)]+)\)")
REPEAT_NOTE = ("\nUWAGA: Twoja poprzednia wersja powtarzała to, co już padło przy stole. "
               "Powiedz i zrób coś NOWEGO - inny pomysł, inne pytanie.")
EMPTY_VALUES = {"", "-", "—", "–", "nic", "brak", "nie", "nie pytam", "nic nie robię", "żadne", "brak pytania"}
QUOTES = "\"'„”“«»*_ "


@dataclass
class FreeTurn:
    """Wypowiedź gracza w rozmowie swobodnej: co mówi, co robi i o co pyta Mistrza Gry."""

    speech: str = ""
    deed: str = ""
    question: str = ""

    def as_message(self) -> str:
        """Jednolinijkowy zapis dla historii widocznej dla innych uczestników."""
        parts = [f"„{self.speech}”" if self.speech else ""]
        if self.deed:
            parts.append(f"(robi: {self.deed})")
        if self.question:
            parts.append(f"(pyta MG: {self.question})")
        return " ".join(p for p in parts if p) or "(milczy)"


def _clean_value(value: str) -> str:
    value = value.strip().strip(QUOTES).strip()
    return "" if value.lower().rstrip(".!") in EMPTY_VALUES else value


def parse_free_turn(text: str) -> FreeTurn:
    """
    Parser odpowiedzi w formacie MÓWIĘ / ROBIĘ / PYTAM MG. Toleruje markdown, brak polskich znaków
    i wiersze kontynuacji. Bez etykiet cały tekst traktujemy jako wypowiedź.
    """
    matches = list(FIELD_LABEL.finditer(text))
    preamble = _clean_value(" ".join(text[: matches[0].start() if matches else len(text)].split()))
    if not matches:
        return FreeTurn(speech=preamble)

    fields: dict[str, list[str]] = {}
    for i, match in enumerate(matches):
        label = match.group("label").upper()
        key = "speech" if label.startswith("M") else "deed" if label.startswith("R") else "question"
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        fields.setdefault(key, []).append(" ".join(text[match.end():end].split()))
    turn = FreeTurn(**{k: _clean_value(" ".join(v)) for k, v in fields.items()})
    if not turn.speech and preamble:
        turn.speech = preamble
    return turn


class PlayerAgent:
    """
    Agent LLM wcielający się w rolę Gracza.
    Odpowiada za:
    - Interpretację persony – wcielanie się w rolę.
    - Analizę sytuacji i reakcję na daną sytuację.
    - Narrację działań – opisywanie jak wykonuje akcje.
    - Interakcję społeczną – rozmowę z innymi uczestnikami.
    """

    def __init__(self, llm, persona: dict, companions: list[str] | None = None):
        """
        Args:
            llm: Model językowy.
            persona: Słownik z opisem postaci, np.
                     {"name": "Arin", "class": "złodziej", "traits": "przebiegły, skryty"}
            companions: Imiona pozostałych członków drużyny.
        """
        self.llm = llm
        self.persona = persona
        self.companions = list(companions or [])
        self.system_prompt = self._build_system_prompt(persona)
        self.last_speech = ""
        self.last_deed = ""
        self.recent_turns: list[FreeTurn] = []   # ostatnie własne wypowiedzi (filtr powtórzeń)
        self.repeat_retries = 0
        self.language_retries = 0

    def _build_system_prompt(self, persona: dict) -> str:
        name = persona.get("name", "Nieznany")
        char_class = persona.get("class", "przygodnik")
        traits = persona.get("traits", "")
        backstory = persona.get("backstory", "")
        party = ""
        if self.companions:
            # Cechy w rodzaju "nie ufa obcym" dotyczą obcych - towarzysz z drużyny nim nie jest.
            party = (f"\nTwoja drużyna: {', '.join(self.companions)}. Znacie się i ufacie sobie, "
                     "działacie razem przeciw zagrożeniom świata.")

        return (
            f"{PLAYER_SYSTEM_PROMPT}\n\n"
            f"Twoja postać: {name}, {char_class}{', ' + persona['gender'] if persona.get('gender') else ''}.\n"
            f"Cechy charakteru: {traits}\n"
            f"Historia postaci: {backstory}"
            f"{party}\n"
            f"Ty JESTEŚ {name}: o sobie mówisz \"ja\", nigdy nie piszesz o {name} w trzeciej osobie."
        )

    def decide_action(self, situation: str, available_actions: list[str] | None = None) -> str:
        """Analizuje sytuację i podejmuje decyzję jako postać gracza (tryb turowy)."""
        actions_text = ""
        declaration = ""
        if available_actions:
            actions_text = "\nDostępne akcje:\n" + "\n".join(f"- {a}" for a in available_actions)
            declaration = (
                "Zakończ odpowiedź osobną linią w formacie: AKCJA: <jedna akcja, którą naprawdę wykonujesz w tej turze, "
                "np. Atakuję Goblina 1>. "
            )

        prompt = (
            f"{self.system_prompt}\n\n"
            f"Sytuacja: {situation}{actions_text}\n\n"
            "Trwa Twoja tura. Co robisz? Opisz swoją akcję w pierwszej osobie, w 1-3 zdaniach. "
            "Mów i działaj wyłącznie jako Twoja postać (nie opisuj działań innych postaci), "
            "wskaż cel po imieniu, jeśli walczysz (np. Goblin 1). "
            "Nie rzucaj kośćmi i nie podawaj wyników rzutów - rozstrzyga je system. "
            f"{declaration}\n"
            "ODPOWIEDZ PO POLSKU."
        )
        return self._polish(prompt)

    def _polish(self, prompt: str) -> str:
        """Odpowiedź modelu z jedną ponowną próbą, gdy nie jest po polsku (angielski, chińskie wtrącenia)."""
        text = str(self.llm.complete(prompt))
        if wrong_language(text):
            self.language_retries += 1
            text = str(self.llm.complete(prompt + LANGUAGE_NOTE))
            if wrong_language(text):
                text = strip_foreign(text)
        return strip_artifacts(text)

    def take_free_turn(self, situation: str, others: list[str] | None = None) -> FreeTurn:
        """
        Rozmowa swobodna: gracz mówi do drużyny, może coś zrobić i zapytać Mistrza Gry.
        `others` to wypowiedzi towarzyszy z tej rundy. Gdy odpowiedź powtarza własne wcześniejsze słowa
        albo pytanie towarzysza, model dostaje jedną ponowną próbę.
        """
        others = list(others or [])
        previous = (f"\nTwoje poprzednie słowa (nie powtarzaj ich): „{self.last_speech}”"
                    if self.last_speech else "")
        if self.last_deed:
            previous += f"\nTwoja poprzednia czynność (zrób coś innego): {self.last_deed}"
        if others:
            previous += "\nTowarzysze powiedzieli już w tej rundzie (nie powtarzaj ich słów ani pytań):\n" + \
                        "\n".join(f"- {o}" for o in others)
        prompt = (
            f"{self.system_prompt}\n\n"
            f"Przebieg sesji:\n{situation}\n{previous}\n\n"
            f"{FREE_TURN_INSTRUCTIONS}\n"
            "ODPOWIEDZ PO POLSKU."
        )
        turn = parse_free_turn(self._polish(prompt))
        if self._repeats(turn, others):
            self.repeat_retries += 1
            turn = parse_free_turn(self._polish(prompt + REPEAT_NOTE))
        self.last_speech = turn.speech or self.last_speech
        self.last_deed = turn.deed
        self.recent_turns = (self.recent_turns + [turn])[-3:]
        return turn

    def _repeats(self, turn: FreeTurn, others: list[str]) -> bool:
        own = self.recent_turns
        # Wiadomości towarzyszy mają postać „mowa” (robi: ...) (pyta MG: ...) - porównujemy części osobno.
        others = [g for o in others for groups in MESSAGE_PARTS.findall(o) for g in groups if g] + others
        return (
            is_repeat(turn.speech, [t.speech for t in own] + others, threshold=0.7)
            or is_repeat(turn.deed, [t.deed for t in own], threshold=0.8)
            or is_repeat(turn.question, [t.question for t in own] + others, threshold=0.7)
        )

    def speak(self, situation: str, interlocutor: str) -> str:
        """Generuje dialog postaci gracza."""
        prompt = (
            f"{self.system_prompt}\n\n"
            f"Rozmawiasz z: {interlocutor}\n"
            f"Sytuacja: {situation}\n\n"
            "Co mówisz?\n"
            "ODPOWIEDZ PO POLSKU."
        )
        return str(self.llm.complete(prompt))
