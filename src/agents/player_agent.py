import random
import re
from dataclasses import dataclass

from .text_utils import clip_words, is_repeat, strip_artifacts, strip_foreign, wrong_language

PLAYER_SYSTEM_PROMPT = """Wcielasz się w postać gracza w sesji RPG i grasz nią jak doświadczony gracz przy stole: \
krótko, z temperamentem i zawsze w charakterze postaci. Twoja postać nie jest grzeczna ani ugodowa na siłę - \
ma ostry charakter, wady i własne zdanie: kpi, klnie pod nosem, sprzecza się z towarzyszami, grozi wrogom \
i nie okazuje im litości. Nie przytakujesz odruchowo, nie dziękujesz za każde słowo i nie powtarzasz \
"musimy być ostrożni". Spory w drużynie są tylko słowne - towarzyszy nigdy nie atakujesz ani im nie szkodzisz. \
Używasz tylko przedmiotów, które masz w ekwipunku.

ZAWSZE ODPOWIADAJ WYŁĄCZNIE PO POLSKU. Nie używaj języka angielskiego."""

FREE_TURN_INSTRUCTIONS = """Teraz Twoja kolej przy stole. Zachowuj się jak gracz na prawdziwej sesji RPG:
- zareaguj na to, co właśnie padło (słowa towarzysza, Mistrza Gry albo napotkanej postaci) - po swojemu,
  zgodnie z charakterem: zgódź się, wyśmiej, zaprotestuj, ponaglij albo rzuć uwagę;
- nie zaczynaj od imienia towarzysza i nie streszczaj sytuacji - przy stole wszyscy ją znają;
- wnieś coś nowego: decyzję, pomysł albo sprzeciw; nie powtarzaj swoich poprzednich słów;
- czynność opisz tylko, gdy naprawdę coś robisz - kilka słów, bez opisywania uczuć i przygotowań;
{question_rule}

Odpowiedz DOKŁADNIE w {line_count}:
MÓWIĘ: <{length}>
ROBIĘ: <kilka słów: co robisz, albo ->{question_line}"""
QUESTION_ALLOWED = ("- Mistrza Gry pytaj tylko wtedy, gdy naprawdę czegoś nie wiesz; inaczej wpisz -.",
                    "trzech liniach", "\nPYTAM MG: <krótkie pytanie do Mistrza Gry o świat, albo ->")
QUESTION_SKIPPED = ("- w tej turze nie pytasz Mistrza Gry - mówisz do drużyny i działasz.", "dwóch liniach", "")
# Szansa, że gracz może w danej turze zapytać MG. Z formatem MÓWIĘ / ROBIĘ / PYTAM MG modele wypełniały
# pytanie w 96% tur, a u ludzi (CRD3) pytajnikiem kończy się 22% wypowiedzi. W pierwszej turze pytać wolno zawsze.
QUESTION_CHANCE = 0.35

# Długość wypowiedzi losowana na każdą turę. W transkryptach Critical Role (zbiór CRD3) mediana wypowiedzi
# gracza to 6 słów, a 46% wypowiedzi ma najwyżej 5 słów; wcześniej nasi gracze mówili zawsze 1-2 zdaniami
# (mediana 23 słowa). (opis dla modelu, twardy limit słów)
LENGTH_HINTS = (
    ("krótki komentarz, okrzyk albo riposta: 2-6 słów", 8),
    ("jedno zdanie", 16),
    ("1-2 zdania, gdy masz plan albo się kłócisz", 30),
)
# Wagi długości zależne od gadatliwości postaci.
VERBOSITY_WEIGHTS = {
    "małomówny": (0.7, 0.25, 0.05),
    "zwięzły": (0.5, 0.35, 0.15),
    "gadatliwy": (0.3, 0.45, 0.25),
}
MAX_DEED_WORDS = 12
MAX_QUESTION_WORDS = 16
# Opis akcji w walce (bez linii AKCJA:) - gracz przy stole mówi "Tnę go przez łeb!", a nie akapit.
MAX_COMBAT_WORDS = 20
DECLARATION_LINE = re.compile(r"^\s*[*_]*AKCJA[*_]*\s*:.*$", re.IGNORECASE | re.MULTILINE)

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
COMBAT_REPEAT_NOTE = ("\nUWAGA: poprzednia wersja powtarzała Twoją wcześniejszą kwestię z walki. "
                      "Powiedz coś innego - nowy okrzyk, nową groźbę albo krótką uwagę o tym, co się właśnie stało.")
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
    # Pozostałości szablonu: "AKCJA: ..." wklejone w rozmowie i "->" po treści ("Ruszam się. ->").
    value = re.sub(r"[*_]*AKCJA[*_]*\s*:.*$", "", value, flags=re.IGNORECASE)
    value = re.sub(r"\s*-+>\s*$", "", value.strip())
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


def _action_body(action: str) -> str:
    """Opis akcji bez linii deklaracji (do porównywania zaczepek)."""
    return DECLARATION_LINE.sub("", action).strip()


def clip_action(text: str, max_words: int = MAX_COMBAT_WORDS) -> str:
    """Skraca opis akcji w walce, zostawiając nietkniętą linię deklaracji "AKCJA: ..."."""
    declarations = DECLARATION_LINE.findall(text)
    body = DECLARATION_LINE.sub("", text).strip()
    clipped = clip_words(body, max_words)
    return "\n\n".join(part for part in (clipped, declarations[-1].strip() if declarations else "") if part)


class PlayerAgent:
    """
    Agent LLM wcielający się w rolę Gracza.
    Odpowiada za:
    - Interpretację persony – wcielanie się w rolę.
    - Analizę sytuacji i reakcję na daną sytuację.
    - Narrację działań – opisywanie jak wykonuje akcje.
    - Interakcję społeczną – rozmowę z innymi uczestnikami.
    """

    def __init__(self, llm, persona: dict, companions: list[str] | None = None, rng=None):
        """
        Args:
            llm: Model językowy.
            persona: Słownik z opisem postaci, np.
                     {"name": "Arin", "class": "złodziej", "traits": "przebiegły, skryty"}
            companions: Imiona pozostałych członków drużyny.
            rng: Generator losowy do wyboru długości wypowiedzi (powtarzalny przy ustalonym seedzie).
        """
        self.llm = llm
        self.rng = rng or random.Random()
        self.persona = persona
        self.companions = list(companions or [])
        self.system_prompt = self._build_system_prompt(persona)
        self.last_speech = ""
        self.last_deed = ""
        self.recent_turns: list[FreeTurn] = []   # ostatnie własne wypowiedzi (filtr powtórzeń)
        self.recent_actions: list[str] = []   # ostatnie kwestie z walki (filtr powtórzeń)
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
                     "działacie razem przeciw zagrożeniom świata - co nie znaczy, że zawsze się zgadzacie.")
        details = "".join(
            f"\n{label}: {persona[key]}"
            for key, label in (("voice", "Sposób mówienia"), ("flaw", "Wada"), ("sample", "Tak mówisz, np.")) if persona.get(key)
        )

        return (
            f"{PLAYER_SYSTEM_PROMPT}\n\n"
            f"Twoja postać: {name}, {char_class}{', ' + persona['gender'] if persona.get('gender') else ''}.\n"
            f"Cechy charakteru: {traits}"
            f"{details}\n"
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
            "Trwa Twoja tura. Co robisz? Powiedz to jak gracz przy stole: najwyżej jedno krótkie zdanie "
            "w pierwszej osobie, z charakterem Twojej postaci (okrzyk, groźba, przekleństwo, zimna uwaga). "
            "Nie opisuj swoich uczuć, oddechu ani przygotowań - tylko to, co robisz. "
            "Mów i działaj wyłącznie jako Twoja postać (nie opisuj działań innych postaci), "
            "wskaż cel po imieniu, jeśli walczysz (np. Goblin 1). "
            "Nie rzucaj kośćmi i nie podawaj wyników rzutów - rozstrzyga je system. "
            f"{declaration}\n"
            "ODPOWIEDZ PO POLSKU."
        )
        action = clip_action(self._without_own_name(self._polish(prompt)))
        if is_repeat(_action_body(action), self.recent_actions, threshold=0.6):
            # W walce gracze powtarzali tę samą zaczepkę ("Theron, twoja nowa babka") po 3 razy.
            self.repeat_retries += 1
            action = clip_action(self._without_own_name(self._polish(prompt + COMBAT_REPEAT_NOTE)))
        self.recent_actions = (self.recent_actions + [_action_body(action)])[-3:]
        return action

    def _without_own_name(self, text: str) -> str:
        """Usuwa etykietę własnego imienia na początku ("Theron: Idź do diabła") - gracz mówi sam za siebie."""
        name = re.escape(self.persona.get("name", ""))
        return re.sub(rf"^\s*[*_]*{name}[*_]*\s*:\s*", "", text) if name else text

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
        length, max_words = self._pick_length()
        may_ask = not self.recent_turns or self.rng.random() < QUESTION_CHANCE
        rule, line_count, question_line = QUESTION_ALLOWED if may_ask else QUESTION_SKIPPED
        instructions = FREE_TURN_INSTRUCTIONS.format(length=length, question_rule=rule, line_count=line_count,
                                                     question_line=question_line)
        prompt = (
            f"{self.system_prompt}\n\n"
            f"Przebieg sesji:\n{situation}\n{previous}\n\n"
            f"{instructions}\n"
            "ODPOWIEDZ PO POLSKU."
        )
        turn = parse_free_turn(self._polish(prompt))
        if self._repeats(turn, others):
            self.repeat_retries += 1
            turn = parse_free_turn(self._polish(prompt + REPEAT_NOTE))
        # Pytanie dopisane mimo zakazu odrzucamy - model i tak wypełniał każdą linię szablonu.
        question = clip_words(turn.question, MAX_QUESTION_WORDS) if may_ask else ""
        turn = FreeTurn(clip_words(self._without_own_name(turn.speech), max_words),
                        clip_words(turn.deed, MAX_DEED_WORDS), question)
        self.last_speech = turn.speech or self.last_speech
        self.last_deed = turn.deed
        self.recent_turns = (self.recent_turns + [turn])[-3:]
        return turn

    def _pick_length(self) -> tuple[str, int]:
        """Losuje długość wypowiedzi w tej turze (opis dla modelu i limit słów) według gadatliwości postaci."""
        weights = VERBOSITY_WEIGHTS.get(self.persona.get("verbosity", ""), VERBOSITY_WEIGHTS["zwięzły"])
        return self.rng.choices(LENGTH_HINTS, weights=weights)[0]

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
