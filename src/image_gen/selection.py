"""
Wybór najlepszego z kilku wariantów obrazu (różne seedy) przy pomocy CLIP.

SD 1.5 przy kilku postaciach w kadrze często gubi bohatera albo rysuje złą liczbę wrogów. Zamiast jednego
losowego obrazu generujemy kilka i wybieramy ten, który najlepiej spełnia warunki sceny ze stanu gry:
- ogólna zgodność z opisem (nagłówek kompozycji + miejsce),
- obecność każdej postaci i każdego rodzaju wroga (średnia i najsłabsza obecność - kara za zgubioną postać),
- zgodność liczby wrogów i liczby wszystkich postaci (klasyfikacja zero-shot CLIP).
"""
from dataclasses import dataclass, field

from .character_sheets import ENEMY_NOUNS, NUMBER_WORDS, sheet_for
from .layout import BOX_LABELS, DETECTOR_QUERIES, EMPTY_LABEL, Figure, expected_counts, plan_layout
from .prompt_builder import composition_header
from .scene_director import SceneSpec

# Waga zgodności liczby postaci (prawdopodobieństwo 0-1) względem podobieństw CLIP (ok. 20-35 punktów).
COUNT_WEIGHT = 8.0
MAX_COUNTED = 6


@dataclass
class SceneCheck:
    description: str
    subjects: list[str] = field(default_factory=list)
    # (opcje tekstowe, indeks poprawnej) - np. ["one goblin", "two goblins", ...], 1
    counts: list[tuple[list[str], int]] = field(default_factory=list)
    # Oczekiwana liczba obiektów każdej klasy detektora, np. {"hero": 2, "goblin": 2}.
    expected: dict[str, int] = field(default_factory=dict)
    # Ramki postaci z układu kadru - zawartość każdej sprawdzana osobno.
    figures: list[Figure] = field(default_factory=list)


def _count_options(singular: str, plural: str, limit: int) -> list[str]:
    return [f"a painting with {NUMBER_WORDS[n]} {singular if n == 1 else plural}" for n in range(1, limit + 1)]


def scene_check(scene: SceneSpec, player_states: list | None = None) -> SceneCheck:
    """Warunki, które powinien spełnić obraz sceny (z liczbami ze stanu gry, nie z LLM)."""
    by_name = {p.name: p for p in player_states or []}
    heroes = list(scene.characters_present)
    groups = [(kind, count) for kind, count in scene.enemy_groups if count > 0 and kind in ENEMY_NOUNS]
    header = composition_header(len(heroes), groups).replace(", wide shot", "")
    description = ", ".join(x for x in (header, scene.location) if x)

    subjects = []
    for name in heroes:
        state = by_name.get(name)
        sheet = sheet_for(name, state.persona if state else None)
        subjects.append(f"a {(sheet.short or sheet.appearance).removeprefix('a ').removeprefix('human ')}")
    subjects += [f"a {ENEMY_NOUNS[kind][0]}" for kind, _ in groups]

    counts = []
    for kind, count in groups:
        if count <= 4:
            counts.append((_count_options(*ENEMY_NOUNS[kind], 4), count - 1))
    total = len(heroes) + sum(count for _, count in groups)
    if 1 <= total <= MAX_COUNTED and (heroes and groups):
        counts.append((_count_options("figure", "figures", MAX_COUNTED), total - 1))
    figures = plan_layout(scene, player_states)
    return SceneCheck(description, subjects, counts, expected_counts(figures), figures)


class CandidatePicker:
    """Ocena wariantów obrazu modelem CLIP (ładowany leniwie, ten sam co w ewaluacji)."""

    def __init__(self, evaluator=None):
        self._evaluator = evaluator

    @property
    def evaluator(self):
        if self._evaluator is None:
            from .evaluation import ImageEvaluator

            self._evaluator = ImageEvaluator()
        return self._evaluator

    def score(self, images: list, check: SceneCheck) -> list[dict]:
        """Składowe oceny każdego obrazu i wynik łączny ("total")."""
        texts = [check.description, *check.subjects]
        cos, _ = self.evaluator.similarity(images, texts)
        results = []
        count_probs = [self.evaluator.similarity(images, options)[1][:, correct] for options, correct in check.counts]
        for i in range(len(images)):
            subjects = [float(v) for v in cos[i, 1:]] if check.subjects else []
            counts = [float(p[i]) for p in count_probs]
            item = {
                "description": round(float(cos[i, 0]), 2),
                "subjects": [round(v, 2) for v in subjects],
                "counts": [round(v, 3) for v in counts],
            }
            total = item["description"]
            if subjects:
                total += sum(subjects) / len(subjects) + min(subjects)
            if counts:
                total += COUNT_WEIGHT * sum(counts) / len(counts)
            item["total"] = round(total, 2)
            results.append(item)
        return results

    def pick(self, images: list, check: SceneCheck) -> tuple[int, list[dict]]:
        scores = self.score(images, check)
        best = max(range(len(images)), key=lambda i: scores[i]["total"])
        return best, scores

    def free(self) -> None:
        if self._evaluator is not None:
            self._evaluator.free()


OWL_MODEL_ID = "google/owlv2-base-patch16-ensemble"
# Próg pewności detekcji i próg nakładania ramek (NMS) - skalibrowane na wariantach z sesji testowej.
DETECTION_THRESHOLD = 0.2
NMS_IOU = 0.5
# Znak wodny/napis: niższy próg (pewność 0.15-0.42 na obrazach z napisem, najwyżej 0.08 bez napisu).
WATERMARK_THRESHOLD = 0.12
WATERMARK_PENALTY = 2.0
# Ramka zaliczona, gdy CLIP przypisuje wycinkowi właściwą postać z prawdopodobieństwem >= progu.
BOX_THRESHOLD = 0.5
# Liczenie detektorem jest mniej pewne niż sprawdzenie ramek (np. poroże uznane za szkielet) - mniejsza waga.
COUNT_PENALTY_WEIGHT = 0.5
# Ramka dużo jaśniejsza od tła poza ramkami (średnia jasność 0-255): biały panel albo kolaż za szkieletem,
# wielka czaszka na pół ramki. Zwykłe postacie w lesie: do +47, panele i czaszki: +71 do +120.
BRIGHT_BOX_JUMP = 60


def bright_boxes(image, figures: list[Figure]) -> list[int]:
    """O ile każda ramka jest jaśniejsza od tła (części obrazu poza wszystkimi ramkami)."""
    from PIL import Image, ImageDraw, ImageStat

    gray = image.convert("L")
    width, height = gray.size
    pixels = [(round(x0 * width), round(y0 * height), round(x1 * width), round(y1 * height))
              for x0, y0, x1, y1 in (f.box for f in figures)]
    outside = Image.new("L", gray.size, 255)
    for box in pixels:
        ImageDraw.Draw(outside).rectangle(box, fill=0)
    if not outside.getbbox():
        return [0 for _ in figures]
    background = ImageStat.Stat(gray, outside).mean[0]
    return [round(ImageStat.Stat(gray.crop(box)).mean[0] - background) for box in pixels]


class DetectionPicker:
    """
    Ocena wariantów detektorem obiektów OWLv2 (otwarty słownik klas): liczy osoby, gobliny, wilki itd.
    i porównuje z liczbą postaci ze stanu gry. CLIP prawie nie rozróżnia liczby postaci (2-20% dla
    poprawnej liczby), a detektor wprost wskazuje brakującą postać albo nadmiarowego wroga.
    Dodatkowo:
    - każda ramka układu sprawdzana osobno (CLIP na wycinku: właściwa postać, inna postać czy samo tło) -
      detektor potrafił policzyć dwa szkielety, gdy w jednej ramce stał człowiek, a w drugiej nie było nikogo;
    - znak wodny albo napis (OWLv2) - kara jak za dwie złe ramki;
    - ramka dużo jaśniejsza od tła (biały panel, wielka czaszka) - kara jak za złą ramkę.
    Kara ("penalty") = złe i jasne ramki + kara za napis + 0.5 x niezgodność liczby;
    wynik = średnia pewność ramek - kara.
    """

    def __init__(self, model_id: str = OWL_MODEL_ID, threshold: float = DETECTION_THRESHOLD, device: str | None = None,
                 evaluator=None):
        self.model_id = model_id
        self.threshold = threshold
        self.device = device
        self._model = None
        self._evaluator = evaluator

    @property
    def evaluator(self):
        if self._evaluator is None:
            from .evaluation import ImageEvaluator

            self._evaluator = ImageEvaluator()
        return self._evaluator

    def _load(self):
        if self._model is None:
            import torch
            from transformers import Owlv2ForObjectDetection, Owlv2Processor

            self.device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
            model = Owlv2ForObjectDetection.from_pretrained(self.model_id).to(self.device).eval()
            self._model = (model, Owlv2Processor.from_pretrained(self.model_id))
        return self._model

    def detect(self, image, classes: list[str], threshold: float | None = None) -> list[tuple[str, float, list[float]]]:
        """
        Detekcje (klasa, pewność, ramka) po usunięciu nakładających się ramek. Detektor dostaje tylko klasy
        oczekiwane w scenie: ogólna klasa "monster" przejmowała szkielety i gobliny.
        """
        import torch
        from torchvision.ops import nms

        model, processor = self._load()
        queries = [(cls, q) for cls in classes for q in DETECTOR_QUERIES.get(cls, [f"a {cls}"])]
        inputs = processor(text=[[q for _, q in queries]], images=image, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = model(**inputs)
        size = max(image.size)   # OWLv2 dopełnia obraz do kwadratu
        result = processor.post_process_grounded_object_detection(
            outputs, threshold=self.threshold if threshold is None else threshold, target_sizes=[(size, size)])[0]
        if len(result["scores"]) == 0:
            return []
        keep = nms(result["boxes"].float(), result["scores"].float(), NMS_IOU)
        return [(queries[int(result["labels"][i])][0], float(result["scores"][i]),
                 [round(float(v)) for v in result["boxes"][i]]) for i in keep]

    def box_scores(self, image, figures: list[Figure]) -> list[float]:
        """
        Prawdopodobieństwo (CLIP, wycinek ramki), że w ramce jest właściwa postać, a nie inna albo samo tło.
        Leżący bohater jest pomijany: mały, skulony przy krawędzi, CLIP rozpoznawał go przypadkowo (0-0.99).
        """
        width, height = image.size
        kinds = {f.kind for f in figures} | {"hero"}
        label = lambda kind: BOX_LABELS.get(kind, f"a {kind}")   # noqa: E731
        probs = []
        for figure in figures:
            if figure.lying:
                continue
            x0, y0, x1, y1 = figure.box
            crop = image.crop((x0 * width, y0 * height, x1 * width, y1 * height))
            own = label(figure.kind)
            others = [label(k) for k in sorted(kinds) if k != figure.kind]
            _, p = self.evaluator.similarity([crop], [own, EMPTY_LABEL, *others])
            probs.append(round(float(p[0, 0]), 3))
        return probs

    def watermark(self, image) -> float:
        hits = self.detect(image, ["watermark"], threshold=WATERMARK_THRESHOLD)
        return max((conf for _, conf, _ in hits), default=0.0)

    def score(self, images: list, check: SceneCheck) -> list[dict]:
        expected = check.expected
        results = []
        for image in images:
            detections = self.detect(image, sorted(expected))
            found: dict[str, list[float]] = {}
            for label, conf, _ in detections:
                found.setdefault(label, []).append(conf)
            counts = {label: len(v) for label, v in found.items()}
            penalty = sum(abs(counts.get(q, 0) - n) for q, n in expected.items())
            penalty += sum(n for q, n in counts.items() if q not in expected)
            confidences = [sum(sorted(found.get(q, []), reverse=True)[:n]) / n for q, n in expected.items()]
            confidence = sum(confidences) / len(confidences) if confidences else 0.0
            item = {"found": counts, "expected": expected, "missing_or_extra": penalty,
                    "confidence": round(confidence, 3)}
            boxes = self.box_scores(image, check.figures) if check.figures else []
            mark = self.watermark(image)
            wrong = sum(p < BOX_THRESHOLD for p in boxes)
            bright = sum(jump > BRIGHT_BOX_JUMP for jump in bright_boxes(image, check.figures)) if check.figures else 0
            item.update(boxes=boxes, wrong_boxes=wrong, bright_boxes=bright, watermark=round(mark, 3))
            item["penalty"] = round(wrong + bright + (WATERMARK_PENALTY if mark else 0.0)
                                    + COUNT_PENALTY_WEIGHT * penalty, 2)
            quality = sum(boxes) / len(boxes) if boxes else confidence
            item["total"] = round(quality - item["penalty"], 3)
            results.append(item)
        return results

    def pick(self, images: list, check: SceneCheck) -> tuple[int, list[dict]]:
        scores = self.score(images, check)
        best = max(range(len(images)), key=lambda i: scores[i]["total"])
        return best, scores

    def free(self) -> None:
        self._model = None
        if self._evaluator is not None:
            self._evaluator.free()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass
