import re
from dataclasses import dataclass

from .character_sheets import (
    ENEMY_NEGATIVES,
    ENEMY_NOUNS,
    NEGATIVE_PROMPT,
    NUMBER_WORDS,
    STYLE_PREFIX,
    STYLE_TRIGGER,
    CharacterSheet,
    sheet_for,
    state_modifiers,
)
from .scene_director import SceneSpec

# Limit tokenizatora CLIP (bez tokenów specjalnych).
CLIP_MAX_TOKENS = 75
# Rezerwa na separator ", " między opisem sceny a blokiem stylu i na niedokładność dekodowania.
SAFETY_TOKENS = 3
# Wagi fragmentów promptu (składnia "(tekst:1.2)", czytana przez ImageGenerator). SD 1.5 gubił postacie,
# gdy w kadrze było ich więcej niż dwie - wzmocnienie bohaterów i wrogów utrzymuje ich na obrazie.
SUBJECT_WEIGHT = 1.2
HEADER_WEIGHT = 1.1
# Styl i negatywny prompt dla GLIGEN: bez "concept art", które z ramkami w rzędzie dawało arkusz postaci.
LAYOUT_STYLE = "cinematic wide shot, realistic fantasy digital painting, dramatic lighting, highly detailed"
# Krótszy niż NEGATIVE_PROMPT, żeby razem z wykluczeniami układu zmieścił się w 75 tokenach.
# Najważniejsze na początku: GLIGEN (SD 1.4) dodawał znaki wodne stocków i nagie postacie.
LAYOUT_NEGATIVE = ("watermark, text, logo, stock photo, nude, naked, shirtless, character sheet, lineup, "
                   "plain background, blurry, deformed, bad anatomy, horse, rider, army, crowd")
# Przemalowanie obszaru wrogów: wrogowie w ludzkiej postaci i wykluczenia ludzkich cech dla pozostałych.
HUMAN_ENEMIES = {"bandyta"}
NON_HUMAN_NEGATIVE = "human, man, woman, human face"
# Tylko w przemalowaniu wrogów (w pierwszym przebiegu "hood" zabrałby Arinowi kaptur).
INPAINT_NEGATIVES = {"szkielet": "hood, hooded cloak, mask, clothes, flesh, skin"}
# Doszlifowanie pojedynczej postaci (wycinek wokół jej ramki): jej własny opis + styl bez "wide shot".
DETAIL_STYLE = "fantasy digital painting, dramatic lighting, sharp focus, highly detailed"
DETAIL_FACE = "detailed face"
DETAIL_NEGATIVE = ("blurry, deformed, disfigured, ugly face, bad anatomy, bad hands, extra limbs, extra fingers, "
                   "watermark, text, nude, naked, white background, plain background, collage, panel, border")
WEIGHTED = re.compile(r"\(([^()]+):(\d+(?:\.\d+)?)\)")


def plain_prompt(prompt: str) -> str:
    """Prompt bez składni wag - do liczenia tokenów i oceny CLIP."""
    return WEIGHTED.sub(r"\1", prompt)


def weighted_segments(prompt: str) -> list[tuple[str, float]]:
    """Dzieli prompt na fragmenty z wagami: "a, (b:1.2), c" -> [("a, ", 1.0), ("b", 1.2), (", c", 1.0)]."""
    segments, pos = [], 0
    for match in WEIGHTED.finditer(prompt):
        if match.start() > pos:
            segments.append((prompt[pos:match.start()], 1.0))
        segments.append((match.group(1), float(match.group(2))))
        pos = match.end()
    if pos < len(prompt):
        segments.append((prompt[pos:], 1.0))
    return [(text, weight) for text, weight in segments if text.strip(" ,")]


def detail_prompt(figure) -> tuple[str, str]:
    """
    (prompt, negatyw) przebiegu na jedną ramkę: tylko opis tej postaci, więc cztery postacie z jednego
    przebiegu GLIGEN przestają wyglądać jak klony. Nieludzkim wrogom negatyw odbiera ludzkie cechy.
    """
    if figure.kind == "hero":   # pełna karta postaci: krótki opis z ramki dawał srebrnowłose klony
        return f"{figure.detail or figure.phrase}, {DETAIL_FACE}, {DETAIL_STYLE}", DETAIL_NEGATIVE
    negative = DETAIL_NEGATIVE if figure.kind in HUMAN_ENEMIES else f"{NON_HUMAN_NEGATIVE}, {DETAIL_NEGATIVE}"
    return f"a single {figure.phrase}, {DETAIL_STYLE}", negative


def _counted(count: int, singular: str, plural: str) -> str:
    if count == 1:
        return f"{'an' if singular[0] in 'aeiou' else 'a'} {singular}"
    return f"{NUMBER_WORDS.get(count, 'several')} {plural}"


def composition_header(heroes: int, enemy_groups: list) -> str:
    """
    Nagłówek z liczbą postaci w kadrze, np. "two human adventurers facing two goblins, wide shot".
    Liczby pochodzą ze stanu gry - SD rysował trzy gobliny zamiast dwóch albo samych wrogów bez drużyny.
    """
    party = "" if heroes <= 0 else _counted(heroes, "human adventurer", "human adventurers")
    foes = " and ".join(_counted(count, *ENEMY_NOUNS[kind]) for kind, count in enemy_groups
                        if count > 0 and kind in ENEMY_NOUNS)
    if party and foes:
        return f"{party} facing {foes}, wide shot"
    if party:
        return f"{party} side by side, wide shot" if heroes > 1 else party
    return foes


@dataclass
class _Part:
    text: str
    keep: int            # priorytet przy skracaniu (0 = zostaje zawsze, wyższe usuwane wcześniej)
    weight: float = 1.0

    def render(self) -> str:
        text = self.text.strip(" ,.")
        return f"({text}:{self.weight:g})" if self.weight != 1.0 else text


class PromptBuilder:
    """
    Składa końcowy prompt dla modelu dyfuzyjnego z czterech źródeł:
    1) nagłówek kompozycji (liczba bohaterów i wrogów ze stanu gry), 2) karty postaci i wygląd wrogów
    (wzmocnione wagą), 3) opis sceny (miejsce, akcja, światło, nastrój), 4) stały blok stylu.
    Blok stylu ma zarezerwowany budżet tokenów. Przy przekroczeniu limitu CLIP usuwane są całe
    fragmenty od najmniej ważnych (nastrój, światło, potem skracana akcja) - postacie i miejsce zostają.
    """

    def __init__(self, style_prefix: str = STYLE_PREFIX, negative: str = NEGATIVE_PROMPT,
                 use_character_sheets: bool = True, use_triggers: bool = True, tokenizer=None):
        self.style_prefix = style_prefix
        self.negative = negative
        self.use_character_sheets = use_character_sheets
        self.use_triggers = use_triggers
        self.tokenizer = tokenizer

    def build(self, scene: SceneSpec, player_states: list | None = None) -> tuple[str, str]:
        """Zwraca (prompt, negative_prompt)."""
        player_states = player_states or []
        by_name = {p.name: p for p in player_states}

        parts: list[_Part] = []
        header = composition_header(len(scene.characters_present), scene.enemy_groups)
        if header:
            parts.append(_Part(header, 0, HEADER_WEIGHT))
        if self.use_character_sheets:
            compact = len(scene.characters_present) > 1
            for name in scene.characters_present:
                state = by_name.get(name)
                sheet: CharacterSheet = sheet_for(name, state.persona if state else None)
                piece = sheet.render(use_trigger=self.use_triggers, compact=compact)
                modifier = state_modifiers(state.hp) if state else ""
                parts.append(_Part(f"{piece}, {modifier}" if modifier else piece, 1, SUBJECT_WEIGHT))
        parts += [_Part(enemy, 1, SUBJECT_WEIGHT) for enemy in scene.enemies]

        mood = ", ".join(scene.mood) if isinstance(scene.mood, (list, tuple)) else scene.mood
        parts += [
            _Part(scene.location, 2),
            _Part(scene.action, 3),
            _Part(scene.time_of_day, 4),
            _Part(scene.lighting, 4),
            _Part(f"{mood} atmosphere" if mood else "", 5),
        ]
        parts = [p for p in parts if p.text and p.text.strip(" ,.")]

        style = f"{STYLE_TRIGGER}, {self.style_prefix}" if self.use_triggers else self.style_prefix
        budget = max(CLIP_MAX_TOKENS - self._count(style) - SAFETY_TOKENS, 10)
        scene_prompt = self._fit(parts, budget)
        return f"{scene_prompt}, {style}", self._negative(scene)

    def build_layout(self, scene: SceneSpec, player_states: list | None = None,
                     describe_enemies: bool = True) -> tuple[str, str]:
        """
        Prompt dla GLIGEN: postacie opisują ramki, więc prompt opisuje całą scenę i tło. Zwykły prompt (karty
        postaci + "concept art") dawał w GLIGEN arkusz postaci: rząd figur na szarym tle, bez lasu.
        `describe_enemies=False` - prompt pierwszego przebiegu, gdy wrogów domaluje osobno build_enemy_inpaint:
        wygląd wrogów w opisie całej sceny przechodził na bohaterów (cztery szkielety zamiast dwóch).
        """
        groups = scene.enemy_groups if describe_enemies else []
        header = composition_header(len(scene.characters_present), groups).replace(", wide shot", "")
        location = scene.location or "a dark forest"
        subject = f"{header} in {location}" if header else location
        if scene.enemy_groups and not describe_enemies:
            subject = f"{subject}, ready for battle"
        mood = ", ".join(scene.mood) if isinstance(scene.mood, (list, tuple)) else scene.mood
        parts = [_Part(f"fantasy battle scene, {subject}" if scene.enemy_groups else subject, 0),
                 *[_Part(sheet_for(name, None).short or name, 1) for name in scene.characters_present],
                 *[_Part(enemy, 1) for enemy in (scene.enemies if describe_enemies else [])],
                 _Part(scene.action if describe_enemies else "", 3), _Part(scene.time_of_day, 4),
                 _Part(scene.lighting, 4), _Part(f"{mood} atmosphere" if mood else "", 5)]
        parts = [p for p in parts if p.text and p.text.strip(" ,.")]
        style = f"{STYLE_TRIGGER}, {LAYOUT_STYLE}" if self.use_triggers else LAYOUT_STYLE
        budget = max(CLIP_MAX_TOKENS - self._count(style) - SAFETY_TOKENS, 10)
        return f"{self._fit(parts, budget)}, {style}", self._negative(scene, LAYOUT_NEGATIVE)

    def build_enemy_inpaint(self, scene: SceneSpec) -> tuple[str, str]:
        """
        Drugi przebieg: przemalowanie ramek wrogów, każdej osobno. Zwraca (kontekst, negatyw): opis wroga
        z ramki dokleja generator ("a single <opis>, <kontekst>"). Prompt nie opisuje bohaterów, więc ich wygląd
        nie może się wymieszać; jedna ramka - jeden wróg, więc liczba się zgadza (wspólny prompt dla całego
        obszaru dawał zwykle jednego wroga zamiast dwóch). Dla wrogów nieludzkich negatyw wyklucza ludzkie cechy.
        """
        location = (scene.location or "a dark forest").split(",")[0]
        parts = [_Part(location, 0), _Part(scene.time_of_day, 4), _Part(scene.lighting, 4)]
        parts = [p for p in parts if p.text and p.text.strip(" ,.")]
        budget = max(CLIP_MAX_TOKENS - self._count(LAYOUT_STYLE) - SAFETY_TOKENS - 25, 10)   # 25 na opis wroga
        negative = self._negative(scene, LAYOUT_NEGATIVE)
        own = [INPAINT_NEGATIVES[kind] for kind, _ in scene.enemy_groups if kind in INPAINT_NEGATIVES]
        if not any(kind in HUMAN_ENEMIES for kind, _ in scene.enemy_groups):
            own.append(NON_HUMAN_NEGATIVE)
        negative = ", ".join([*own, negative])
        return f"{self._fit(parts, budget)}, {LAYOUT_STYLE}", negative

    def _negative(self, scene: SceneSpec, base: str | None = None) -> str:
        extra = [ENEMY_NEGATIVES[kind] for kind, _ in scene.enemy_groups if kind in ENEMY_NEGATIVES]
        if base:   # krótki negatywny prompt GLIGEN - dodatki po nim
            return ", ".join([base, *extra])
        # Dodatki na początku: wspólny negatywny prompt ma ok. 66 tokenów, a dalsze są ucinane (limit 75).
        return ", ".join([*extra, self.negative])

    def _fit(self, parts: list[_Part], budget: int) -> str:
        """Usuwa najmniej ważne fragmenty, aż prompt zmieści się w limicie tokenów CLIP."""
        def joined(items):
            return ", ".join(p.render() for p in items)

        def size(items):
            return self._count(plain_prompt(joined(items)))

        for level in (5, 4):
            if size(parts) <= budget:
                return joined(parts)
            parts = [p for p in parts if p.keep < level]
        action = next((p for p in parts if p.keep == 3), None)
        while action and size(parts) > budget:
            words = action.text.split()
            if len(words) <= 4:
                parts = [p for p in parts if p is not action]
                break
            action.text = " ".join(words[:-2]).rstrip(" ,;:-")
        if size(parts) <= budget:
            return joined(parts)
        # Długa sceneria ("dark misty forest at night, black tree trunks, ...") - zostaje pierwszy człon.
        for part in parts:
            if part.keep == 2 and "," in part.text:
                part.text = part.text.split(",")[0]
        if size(parts) <= budget:
            return joined(parts)
        # Ostateczność: same postacie i miejsce są za długie - ucinamy tekst bez wag.
        return self._truncate(plain_prompt(joined(parts)), budget)

    def build_raw(self, text: str) -> tuple[str, str]:
        """Prompt bez udziału LLM i kart postaci (baseline): surowy tekst + blok stylu."""
        style = f"{STYLE_TRIGGER}, {self.style_prefix}" if self.use_triggers else self.style_prefix
        budget = max(CLIP_MAX_TOKENS - self._count(style) - SAFETY_TOKENS, 10)
        return f"{self._truncate(text.strip(' ,.'), budget)}, {style}", self.negative

    def _count(self, text: str) -> int:
        if self.tokenizer is not None:
            return len(self.tokenizer(text, add_special_tokens=False)["input_ids"])
        # Szacunek bez tokenizatora: ~1.3 tokenu na słowo.
        return int(len(text.split()) * 1.3) + 1

    def _truncate(self, text: str, max_tokens: int) -> str:
        if self._count(text) <= max_tokens:
            return text
        if self.tokenizer is not None:
            ids = self.tokenizer(text, add_special_tokens=False)["input_ids"]
            return self.tokenizer.decode(ids[:max_tokens]).strip(" ,")
        return " ".join(text.split()[: int(max_tokens / 1.3)]).strip(" ,")
