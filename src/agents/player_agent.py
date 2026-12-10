import random
import re
from dataclasses import dataclass

from .text_utils import clip_words, is_repeat, safe_complete, strip_artifacts, strip_foreign, wrong_language

PLAYER_SYSTEM_PROMPT = """Wcielasz się w postać gracza w sesji RPG i grasz nią jak doświadczony gracz przy stole: krótko, z temperamentem i zawsze w charakterze postaci. Twoja postać ma ostry charakter, wady i własne zdanie - nie jest grzeczna ani ugodowa na siłę i nie przytakuje odruchowo. Ale jak prawdziwa drużyna: raz kpicie, raz się kłócicie, raz planujecie, a gdy komuś dzieje się krzywda - ratujecie go. Prawdziwym przeciwnikiem jest świat i jego potwory, nie towarzysze. Nie dziękujesz za każde słowo i nie powtarzasz "musimy być ostrożni". Towarzyszy nigdy nie atakujesz ani im nie szkodzisz. Używasz tylko przedmiotów, które masz w ekwipunku.

ZAWSZE ODPOWIADAJ WYŁĄCZNIE PO POLSKU. Nie używaj języka angielskiego."""

FREE_TURN_INSTRUCTIONS = """Teraz Twoja kolej przy stole. Zachowuj się jak gracz na prawdziwej sesji RPG:
- {intent};
- nie zaczynaj od imienia towarzysza i nie streszczaj sytuacji - przy stole wszyscy ją znają;
- nie powtarzaj swoich poprzednich słów; czynność opisz tylko, gdy naprawdę coś robisz - kilka słów,
  bez opisywania uczuć i przygotowań;
{question_rule}

Odpowiedz DOKŁADNIE w {line_count}:
MÓWIĘ: <{length}{silence}>
ROBIĘ: <kilka słów: co robisz, albo ->{question_line}"""
# Co gracz robi w tej wypowiedzi - losuje to orkiestrator (wagi z persony i sytuacji), a model tylko wykonuje.
# Wcześniej prompt kazał zawsze "kpić i sprzeczać się z towarzyszami" i prawie każda kwestia była przytykiem.
INTENTS = {
    "zaczepka": "zaczep kogoś po swojemu - kpina, przytyk albo prowokacja (towarzysza, postaci obok albo losu)",
    "plan": "przejmij inicjatywę: zaproponuj konkretnie, co drużyna robi teraz i dlaczego",
    "wsparcie": "pokaż, że zależy Ci na drużynie - szorstko, po swojemu, ale szczerze (osłona, ostrzeżenie, pomoc)",
    "obserwacja": "zbadaj albo zrób coś konkretnego w otoczeniu i powiedz, co Cię zaciekawiło",
    "pytanie": "zapytaj Mistrza Gry o coś, czego Twoja postać nie wie, a co pomoże podjąć decyzję",
    "żart": "rzuć żart albo cierpką uwagę, która rozładuje napięcie",
    "cel": "nawiąż do tego, na czym Ci osobiście zależy: {goal}",
    "npc": "zwróć się wprost do postaci obok ({npc}): wypytaj, targuj się, zagroź albo zakpij",
    "odpowiedź": "odpowiedz wprost {who} na to, co przed chwilą do Ciebie powiedział(a): zgódź się, odszczekaj albo zripostuj",
    "rana": "{who} jest w złym stanie - zareaguj po swojemu: opatrz, podaj coś, poderwij albo zaklnij nad nim",
    "ominięcie": ("w pobliżu czai się {threat} - spróbuj to ominąć bez walki ({methods}): powiedz drużynie, "
                  "co robicie, i w ROBIĘ napisz konkretnie, co Ty robisz (np. „{example}”)"),
    "odpoczynek": "jest chwila spokoju: powiedz coś o sobie albo o tym, co przeszliście, albo zrób coś przy postoju",
}
SILENCE_OPTION = ", albo - jeśli tylko coś robisz w milczeniu"
# Rozmowa przy stole poza postacią (prawdziwi gracze żartują, cieszą się z rzutów, pytają o zasady).
TABLE_TALK_PROMPT = """Jesteś graczem siedzącym przy stole na sesji RPG. Teraz mówisz jako TY - człowiek przy stole,
NIE jako Twoja postać ({name}, {char_class}). Co ostatnio działo się w grze:
{situation}

Rzuć JEDNĄ krótką kwestię poza grą (najwyżej 12 słów): {trigger}.
Mów o kościach, zasadach, przekąskach, o tym, jak grają inni przy stole, albo żartuj z sytuacji -
własnymi słowami, nawiązując do tego, co się właśnie stało. Nie opisuj, co robi postać, nie pisz w trzeciej osobie i nie cytuj postaci. Bez cudzysłowu.
ODPOWIEDZ PO POLSKU."""
# Tematy rozmowy poza grą - orkiestrator wybiera najrzadziej używany (wcześniej co trzecia kwestia była prośbą o naradę).
TABLE_TALK_TRIGGERS = {
    "żart": "żart albo komentarz o tym, co się właśnie stało w grze",
    "zasady": "pytanie do Mistrza Gry o zasady, o kości albo o to, ile jeszcze wytrzyma Twoja postać",
    "gracz": "komentarz do innego gracza o tym, jak gra (z przymrużeniem oka)",
    "narada": "prośba o chwilę narady, zanim drużyna coś zdecyduje",
    "przerwa": "coś spoza gry: przekąski, herbata, krótka przerwa, która godzina",
}
# Znaki, które w kwestii przy stole zdradzają zepsutą odpowiedź modelu ("zanim() wyznaczimy.Niech.Wszyscy.pod}").
BROKEN_TALK = re.compile(r"[(){}\[\]<>_|\\]|\.[A-ZĄĆĘŁŃÓŚŹŻa-ząćęłńóśźż]")
MAX_TABLE_TALK_WORDS = 14
FINISHER_PROMPT = """{system}

Co się dzieje: {situation}

Twój cios właśnie powala {target}. Mistrz Gry pyta: „Jak go wykańczasz?”
Opisz to JEDNYM krótkim, obrazowym zdaniem w pierwszej osobie, Twoją bronią ({weapon}). Bez liczb i bez rzutów.
ODPOWIEDZ PO POLSKU."""
REACTION_PROMPT = """{system}

Właśnie stało się: {event}
Wykrzyknij JEDNĄ krótką reakcję (2-8 słów), w charakterze Twojej postaci - bez opisu i bez cudzysłowu.
ODPOWIEDZ PO POLSKU."""
MAX_REACTION_WORDS = 10
MAX_FINISHER_WORDS = 25
QUESTION_ALLOWED = ("- jeśli naprawdę czegoś nie wiesz, zapytaj Mistrza Gry; inaczej wpisz -.",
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
COMBAT_REPEAT_NOTE = ("\nUWAGA: poprzednia wersja powtarzała kwestię, która już padła w tej walce (Twoją albo "
                      "towarzysza). Powiedz coś innego - nowy okrzyk, nową groźbę albo krótką uwagę o tym, "
                      "co się właśnie stało.")
OPENING_NOTE = ("\nUWAGA: poprzednia wersja zaczynała się tak samo jak niedawne kwestie drużyny (\"{opening}…\"). "
                "Zacznij inaczej, własnymi słowami.")
SELF_NAME_NOTE = ("\nUWAGA: poprzednia wersja mówiła o Tobie po imieniu ({name}) albo w trzeciej osobie. "
                  "Jesteś {name} - mów w pierwszej osobie (\"ja\", \"tnę\", \"idę\") i nie wymieniaj swojego imienia.")
ABSENT_NOTE = ("\nUWAGA: {names} już odeszli i ich tu nie ma - nie zwracaj się do nich. "
               "Mów do drużyny albo działaj.")
EMPTY_VALUES = {"", "-", "—", "–", "nic", "brak", "nie", "nie pytam", "nic nie robię", "żadne", "brak pytania"}
QUOTES = "\"'„”“«»*_ "


def _opening(text: str) -> str:
    return " ".join(w.strip(",.!?:;…").lower() for w in text.split()[:2])


def bad_table_talk(text: str, names: list[str], previous: list[str]) -> bool:
    """Czy kwestia „przy stole” jest zepsuta, powtórzona albo grana postacią zamiast mówiona przez gracza."""
    if not text or BROKEN_TALK.search(text) or any(q in text for q in '„”"'):
        return True
    # "Serio, znowu jedynka?" trzy razy w sesji - ten sam początek to ta sama kwestia w innym przebraniu.
    if any(_opening(text) == _opening(p) for p in previous if p):
        return True
    first = text.split()[0].strip(",.!?:;").lower()
    stems = [n.lower()[:5] for n in names if n]
    # "Arin zwraca się ostro…" (opis w trzeciej osobie); zwrot "Arin, serio?" jest w porządku.
    if any(first.startswith(stem) for stem in stems) and not text.split()[0].endswith(","):
        return True
    return is_repeat(text, previous, threshold=0.6)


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


def action_body(action: str) -> str:
    """Opis akcji bez linii deklaracji (do porównywania zaczepek)."""
    return DECLARATION_LINE.sub("", action).strip()


_action_body = action_body


def opening(text: str) -> str:
    """Dwa pierwsze słowa kwestii ("znowu krwawi", "nie mam") - zwroty, którymi drużyna zaczynała co drugą kwestię."""
    words = re.findall(r"[^\W\d_]+", text.lower())
    return " ".join(words[:2]) if len(words) >= 3 else ""


def name_pattern(name: str) -> re.Pattern:
    """Imię w dowolnym przypadku: Theron, Therona, Theronie; Lyra, Lyry, Lyrze, Lyrą."""
    stem = name[:-1] if name.lower().endswith("a") and len(name) > 3 else name
    return re.compile(rf"\b{re.escape(stem)}\w{{0,3}}\b", re.IGNORECASE)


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
            for key, label in (("voice", "Sposób mówienia"), ("flaw", "Wada"), ("soft_spot", "Druga strona charakteru"),
                               ("goal", "Twój osobisty cel"), ("sample", "Tak mówisz, np.")) if persona.get(key)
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

    def decide_action(self, situation: str, available_actions: list[str] | None = None,
                      recent: list[str] | None = None, absent: list[str] | None = None,
                      speak: bool = True, focus: str = "") -> str:
        """
        Analizuje sytuację i podejmuje decyzję jako postać gracza (tryb turowy). `recent` to ostatnie kwestie
        całej drużyny (gracze kopiowali sobie zaczepki), `absent` - NPC, którzy już odeszli.
        `speak=False`: gracz w tej turze nic nie mówi, tylko działa (przy stole nikt nie rzuca okrzyku co turę).
        `focus` to najważniejsza rzecz w tej chwili (padł towarzysz, wróg, którego postać nienawidzi).
        """
        recent = [r for r in (recent or []) if r]
        actions_text = ""
        declaration = ""
        if available_actions:
            actions_text = "\nDostępne akcje:\n" + "\n".join(f"- {a}" for a in available_actions)
            declaration = (
                "Zakończ odpowiedź osobną linią w formacie: AKCJA: <jedna akcja, którą naprawdę wykonujesz w tej turze, "
                "np. Atakuję Goblina 1>. "
            )

        voice = ("Powiedz to jak gracz przy stole: najwyżej jedno krótkie zdanie w pierwszej osobie, z charakterem "
                 "Twojej postaci (okrzyk, groźba, przekleństwo, zimna uwaga, rozkaz dla drużyny). "
                 if speak else
                 "Tym razem nic nie mówisz - napisz tylko w kilku słowach, co robisz (np. \"Tnę go przez łeb.\"). ")
        focus_block = f"NAJWAŻNIEJSZE TERAZ: {focus}\n\n" if focus else ""
        prompt = (
            f"{self.system_prompt}\n\n"
            f"Sytuacja: {situation}{actions_text}\n\n"
            f"{focus_block}"
            f"Trwa Twoja tura. Co robisz? {voice}"
            "Nie opisuj swoich uczuć, oddechu ani przygotowań - tylko to, co robisz. "
            "Mów i działaj wyłącznie jako Twoja postać (nie opisuj działań innych postaci), "
            "wskaż cel po imieniu, jeśli walczysz (np. Goblin 1). "
            "Nie rzucaj kośćmi i nie podawaj wyników rzutów - rozstrzyga je system. "
            f"{declaration}\n"
            f"{self._recent_block(recent)}"
            "ODPOWIEDZ PO POLSKU."
        )
        action = clip_action(self._without_own_name(self._polish(prompt)))
        # W walce gracze powtarzali tę samą zaczepkę ("Theron, twoja nowa babka") po 3 razy, kopiowali
        # kwestie towarzyszy słowo w słowo i zaczynali co drugą od "Znowu krwawi?".
        notes = self._problems(action_body(action), self.recent_actions + recent, recent, absent,
                               threshold=0.6, repeat_note=COMBAT_REPEAT_NOTE)
        if notes:
            self.repeat_retries += 1
            action = clip_action(self._without_own_name(self._polish(prompt + "".join(notes))))
        action = self._first_person(action)
        self.recent_actions = (self.recent_actions + [action_body(action)])[-3:]
        return action

    @staticmethod
    def _recent_block(recent: list[str]) -> str:
        if not recent:
            return ""
        return ("Ostatnio przy stole padło (nie powtarzaj tych słów i nie zaczynaj tak samo):\n"
                + "\n".join(f"- {line}" for line in recent[-4:]) + "\n")

    def _problems(self, text: str, similar_to: list[str], recent: list[str], absent: list[str] | None,
                  threshold: float, repeat_note: str) -> list[str]:
        """Uwagi do ponownej próby: powtórka, ten sam początek co niedawne kwestie, własne imię, nieobecni NPC."""
        notes = []
        if is_repeat(text, similar_to, threshold=threshold):
            notes.append(repeat_note)
        start = opening(text)
        if start and start in {opening(line) for line in recent + self.recent_actions[-2:]}:
            notes.append(OPENING_NOTE.format(opening=start))
        name = self.persona.get("name", "")
        if name and name_pattern(name).search(text):
            notes.append(SELF_NAME_NOTE.format(name=name))
        gone = [n for n in (absent or []) if n and name_pattern(n).search(text)]
        if gone:
            notes.append(ABSENT_NOTE.format(names=", ".join(gone)))
        return notes

    def _first_person(self, text: str) -> str:
        """Ostatnia deska ratunku: zwrot do samego siebie na początku ("Theron, podnoszę miecz") znika."""
        name = self.persona.get("name", "")
        if not name:
            return text
        fixed = re.sub(rf"^\s*{name_pattern(name).pattern}\s*,\s*", "", text, flags=re.IGNORECASE)
        return fixed[:1].upper() + fixed[1:] if fixed != text and fixed else text

    def _without_own_name(self, text: str) -> str:
        """Usuwa etykietę własnego imienia na początku ("Theron: Idź do diabła") - gracz mówi sam za siebie."""
        name = re.escape(self.persona.get("name", ""))
        return re.sub(rf"^\s*[*_]*{name}[*_]*\s*:\s*", "", text) if name else text

    def _polish(self, prompt: str) -> str:
        """Odpowiedź modelu z jedną ponowną próbą, gdy nie jest po polsku (angielski, chińskie wtrącenia)."""
        text = safe_complete(self.llm, prompt)
        if wrong_language(text):
            self.language_retries += 1
            text = safe_complete(self.llm, prompt + LANGUAGE_NOTE)
            if wrong_language(text):
                text = strip_foreign(text)
        return strip_artifacts(text)

    def take_free_turn(self, situation: str, others: list[str] | None = None, recent: list[str] | None = None,
                       absent: list[str] | None = None, intent: str = "", may_ask: bool | None = None,
                       allow_silence: bool = False) -> FreeTurn:
        """
        Rozmowa swobodna: gracz mówi do drużyny, może coś zrobić i zapytać Mistrza Gry.
        `others` to wypowiedzi towarzyszy z tej rundy, `recent` - ostatnie kwestie całej drużyny, `absent` - NPC,
        którzy już odeszli. Gdy odpowiedź powtarza wcześniejsze słowa (swoje albo cudze), zaczyna się tak samo
        jak niedawne kwestie, mówi o sobie po imieniu albo zwraca się do nieobecnych, model dostaje jedną
        ponowną próbę. `intent` mówi, co gracz robi w tej wypowiedzi (losuje orkiestrator), `may_ask` - czy wolno
        mu zapytać MG (domyślnie losowo), `allow_silence` - czy może tylko coś zrobić, nic nie mówiąc.
        """
        others = list(others or [])
        recent = [r for r in (recent or []) if r]
        previous = (f"\nTwoje poprzednie słowa (nie powtarzaj ich): „{self.last_speech}”"
                    if self.last_speech else "")
        if self.last_deed:
            previous += f"\nTwoja poprzednia czynność (zrób coś innego): {self.last_deed}"
        if others:
            previous += "\nTowarzysze powiedzieli już w tej rundzie (nie powtarzaj ich słów ani pytań):\n" + \
                        "\n".join(f"- {o}" for o in others)
        length, max_words = self._pick_length()
        if may_ask is None:
            may_ask = not self.recent_turns or self.rng.random() < QUESTION_CHANCE
        rule, line_count, question_line = QUESTION_ALLOWED if may_ask else QUESTION_SKIPPED
        intent = intent or ("zareaguj na to, co właśnie padło (słowa towarzysza, Mistrza Gry albo napotkanej postaci) "
                            "- po swojemu: zgódź się, wyśmiej, zaprotestuj, ponaglij albo wnieś pomysł")
        instructions = FREE_TURN_INSTRUCTIONS.format(intent=intent, length=length, question_rule=rule,
                                                     line_count=line_count, question_line=question_line,
                                                     silence=SILENCE_OPTION if allow_silence else "")
        prompt = (
            f"{self.system_prompt}\n\n"
            f"Przebieg sesji:\n{situation}\n{previous}\n\n"
            f"{instructions}\n"
            "ODPOWIEDZ PO POLSKU."
        )
        turn = parse_free_turn(self._polish(prompt))
        notes = self._turn_problems(turn, others, recent, absent)
        if notes:
            self.repeat_retries += 1
            turn = parse_free_turn(self._polish(prompt + "".join(notes)))
        # Pytanie dopisane mimo zakazu odrzucamy - model i tak wypełniał każdą linię szablonu.
        question = clip_words(turn.question, MAX_QUESTION_WORDS) if may_ask else ""
        turn = FreeTurn(clip_words(self._first_person(self._without_own_name(turn.speech)), max_words),
                        clip_words(turn.deed, MAX_DEED_WORDS), question)
        self.last_speech = turn.speech or self.last_speech
        self.last_deed = turn.deed
        self.recent_turns = (self.recent_turns + [turn])[-3:]
        return turn

    def _pick_length(self) -> tuple[str, int]:
        """Losuje długość wypowiedzi w tej turze (opis dla modelu i limit słów) według gadatliwości postaci."""
        weights = VERBOSITY_WEIGHTS.get(self.persona.get("verbosity", ""), VERBOSITY_WEIGHTS["zwięzły"])
        return self.rng.choices(LENGTH_HINTS, weights=weights)[0]

    def _repeats(self, turn: FreeTurn, others: list[str], recent: list[str] | None = None) -> bool:
        own = self.recent_turns
        # Wiadomości towarzyszy mają postać „mowa” (robi: ...) (pyta MG: ...) - porównujemy części osobno.
        others = [g for o in others for groups in MESSAGE_PARTS.findall(o) for g in groups if g] + others
        return (
            is_repeat(turn.speech, [t.speech for t in own] + others + list(recent or []), threshold=0.7)
            or is_repeat(turn.deed, [t.deed for t in own], threshold=0.8)
            or is_repeat(turn.question, [t.question for t in own] + others, threshold=0.7)
        )

    def _turn_problems(self, turn: FreeTurn, others: list[str], recent: list[str],
                       absent: list[str] | None) -> list[str]:
        notes = [REPEAT_NOTE] if self._repeats(turn, others, recent) else []
        spoken_now = [g for o in others for groups in MESSAGE_PARTS.findall(o) for g in groups[:1] if g]
        own = [t.speech for t in self.recent_turns[-2:]]
        start = opening(turn.speech)
        if start and start in {opening(line) for line in recent + spoken_now + own}:
            notes.append(OPENING_NOTE.format(opening=start))
        name = self.persona.get("name", "")
        if name and name_pattern(name).search(f"{turn.speech} {turn.deed}"):
            notes.append(SELF_NAME_NOTE.format(name=name))
        everything = f"{turn.speech} {turn.deed} {turn.question}"
        gone = [n for n in (absent or []) if n and name_pattern(n).search(everything)]
        if gone:
            notes.append(ABSENT_NOTE.format(names=", ".join(gone)))
        return notes

    def table_talk(self, situation: str, trigger: str = "", previous: list[str] | None = None,
                   party: list[str] | None = None) -> str:
        """
        Kwestia gracza poza postacią (żart przy stole, reakcja na rzut, pytanie o zasady). Kwestia zepsuta,
        powtórzona albo grana postacią (opis w trzeciej osobie, cytat) dostaje jedną ponowną próbę, potem
        zwracamy "" - lepiej nic nie powiedzieć niż udawać rozmowę przy stole.
        """
        trigger = trigger or self.rng.choice(list(TABLE_TALK_TRIGGERS.values()))
        prompt = TABLE_TALK_PROMPT.format(name=self.persona.get("name", ""),
                                          char_class=self.persona.get("class", "przygodnik"),
                                          situation=situation[-600:] or "(początek sesji)", trigger=trigger)
        names = list(party or []) + [self.persona.get("name", "")]
        for attempt in range(2):
            raw = self._polish(prompt if attempt == 0 else prompt + "\nUWAGA: mów jako człowiek przy stole, "
                               "krótko i inaczej niż wcześniej - nie opisuj postaci.")
            text = clip_words(" ".join(raw.split()).strip().strip('"„”'), MAX_TABLE_TALK_WORDS)
            if not bad_table_talk(text, names, previous or []):
                return text
        return ""

    def finishing_move(self, situation: str, target: str, weapon: str) -> str:
        """Gracz sam opisuje, jak dobija wroga (prawdziwy MG pyta wtedy: „Jak go wykańczasz?”)."""
        prompt = FINISHER_PROMPT.format(system=self.system_prompt, situation=situation[-600:], target=target,
                                        weapon=weapon or "to, co masz w ręku")
        text = self._first_person(self._without_own_name(self._polish(prompt))).strip().strip('"„”')
        return clip_words(" ".join(text.split()), MAX_FINISHER_WORDS)

    def react(self, event: str) -> str:
        """Krótka, odruchowa reakcja na ważne zdarzenie (upadek towarzysza) - poza kolejnością tur."""
        prompt = REACTION_PROMPT.format(system=self.system_prompt, event=event)
        text = self._first_person(self._without_own_name(self._polish(prompt))).strip().strip('"„”')
        return clip_words(" ".join(text.split()), MAX_REACTION_WORDS)

    def speak(self, situation: str, interlocutor: str) -> str:
        """Generuje dialog postaci gracza."""
        prompt = (
            f"{self.system_prompt}\n\n"
            f"Rozmawiasz z: {interlocutor}\n"
            f"Sytuacja: {situation}\n\n"
            "Co mówisz?\n"
            "ODPOWIEDZ PO POLSKU."
        )
        return safe_complete(self.llm, prompt)
