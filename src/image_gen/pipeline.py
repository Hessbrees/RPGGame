import logging
from dataclasses import dataclass
from pathlib import Path

from src.game_state.mechanics import pick_weapon

from .character_sheets import ENEMY_NOUNS, ENEMY_VISUALS, ENEMY_VISUALS_PLURAL, NUMBER_WORDS, WEAPONS_EN
from .config import ImageGenConfig
from .gallery import Gallery, ImageRecord
from .image_generator import ImageGenerator, release_ollama
from .prompt_builder import PromptBuilder
from .scene_director import GENDER_EN, SceneDirector, SceneSpec
from .layout import Figure, plan_layout
from .selection import CandidatePicker, DetectionPicker, SceneCheck, scene_check

logger = logging.getLogger(__name__)

# Kandydatami do ilustracji są tylko narracje GM; luźny dialog i same akcje pomijamy (oszczędność wywołań LLM).
ILLUSTRATABLE_TYPES = {"narration"}
# Odstęp seedów kolejnych wariantów tej samej sceny (seedy scen różnią się o 1, więc się nie pokrywają).
CANDIDATE_SEED_STEP = 1000


@dataclass
class RenderJob:
    turn: int
    scene: SceneSpec
    prompt: str
    negative_prompt: str
    seed: int
    event_id: int | None = None
    check: SceneCheck | None = None
    figures: list[Figure] | None = None
    inpaint: tuple[str, str] | None = None   # kontekst (tło, styl) i negatyw przemalowania ramek wrogów
    # Prompt doszlifowania: pełny opis jak przy zwykłym SD (karty postaci, akcja, światło, "concept art").
    # Kompozycję i liczbę postaci daje GLIGEN, a ten prompt - wygląd, który dawał ładne obrazy bez ramek.
    refine_prompt: tuple[str, str] | None = None


class IllustrationPipeline:
    """
    Łączy cały tor: zdarzenie -> filtr ważności -> SceneDirector (LLM) -> PromptBuilder ->
    ImageGenerator -> Gallery.

    Tryby (patrz ImageGenConfig.mode):
    - inline:   obraz powstaje od razu po zdarzeniu (Ollama jest wyładowywana na czas generowania),
    - deferred: sceny trafiają do kolejki, a render następuje w flush() po zakończeniu sesji
                (LLM i model dyfuzyjny nigdy nie rywalizują o VRAM).
    """

    def __init__(self, llm, config: ImageGenConfig | None = None, setting: str = ""):
        self.config = config or ImageGenConfig()
        # Angielski opis scenerii scenariusza (miejsce i pora dnia) - kotwiczy miejsce na wszystkich obrazach.
        self.setting = setting
        self.picker = DetectionPicker() if self.config.picker == "detector" else CandidatePicker()
        self.director = SceneDirector(llm)
        self.builder = PromptBuilder(use_triggers=bool(self.config.lora_paths))
        self.generator = ImageGenerator(self.config)
        self.gallery = Gallery(self.config.output_dir) if self.config.enabled else None
        self.queue: list[RenderJob] = []
        self._last_turn: int | None = None
        self._counter = len(self.gallery) if self.gallery else 0
        self._tokenizer_ready = False
        self.items_seen: dict[str, None] = {}   # przedmioty z ekwipunku w sesji (do ikonek)

    # ------------------------------------------------------------------
    def on_event(self, message: dict, game_state, events: list[str], lore_context="") -> Path | None:
        """
        Wywoływane przez orkiestrator po każdej wiadomości na szynie komunikacyjnej.
        `lore_context` może być tekstem albo funkcją bez argumentów, wywoływaną dopiero po tanich filtrach
        (limit obrazów, odstęp tur), żeby nie wykonywać zbędnych zapytań RAG.
        """
        if not self.config.enabled:
            return None
        for player in getattr(game_state, "players", []) or []:
            self.items_seen.update(dict.fromkeys(i.strip().lower() for i in getattr(player, "inventory", []) or []
                                                 if i and i.strip()))
        if message.get("type") not in ILLUSTRATABLE_TYPES:
            return None

        turn = message.get("turn", 0)
        priority = bool(message.get("priority"))   # np. pojawienie się wrogów - omija odstęp i tempo
        used = self._counter + len(self.queue)
        if used >= self.config.max_images:
            return None
        if not priority:
            if used >= self.config.max_images - self.config.reserved_images():
                return None
            if self._last_turn is not None and turn - self._last_turn < self.config.min_turn_gap:
                return None
            if not self._on_pace(turn, used):
                return None

        if callable(lore_context):
            lore_context = lore_context()
        job = self.plan_scene(message, game_state, events, lore_context)

        is_opening = self._last_turn is None and self._counter == 0
        if job.scene.importance < self.config.importance_threshold and not (is_opening or priority):
            logger.info("Pominięto scenę (ważność %d < %d)", job.scene.importance, self.config.importance_threshold)
            return None
        self._last_turn = turn

        if self.config.mode == "deferred":
            self.queue.append(job)
            return None
        return self._render(job)

    def plan_scene(self, message: dict, game_state, events: list[str], lore_context: str = "") -> RenderJob:
        """Opis sceny (reżyser) i prompt dla zdarzenia, bez filtrów - także do ponownego renderu sesji."""
        names = [p.name for p in game_state.players]
        scene = self.director.analyze(events, names, lore_context,
                                      character_info=self._character_info(game_state),
                                      enemies=self._enemies(game_state),
                                      weapons=self._weapons(game_state),
                                      genders=self._genders(game_state),
                                      setting=self.setting)
        scene.enemy_groups = self._enemy_groups(game_state)
        if scene.enemy_groups:
            # W walce cała drużyna jest w kadrze - reżyser często wybierał jedną postać i druga znikała.
            scene.characters_present = names

        self._ensure_tokenizer()
        figures = plan_layout(scene, game_state.players, self.config.width / self.config.height) if self.config.layout == "gligen" else []
        inpaint = refine_prompt = None
        if figures:
            # Postacie opisują ramki GLIGEN, a prompt - całą scenę z tłem. Przy przemalowaniu wrogów pierwszy
            # przebieg nie opisuje ich wyglądu (przechodził na bohaterów), dodaje go dopiero drugi.
            split = (self.config.enemy_inpaint and scene.characters_present
                     and any(kind in self.config.inpaint_kinds for kind, _ in scene.enemy_groups))
            prompt, negative = self.builder.build_layout(scene, describe_enemies=not split)
            if split:
                inpaint = self.builder.build_enemy_inpaint(scene)
            refine_prompt = self.builder.build(scene, game_state.players)
        else:
            prompt, negative = self.builder.build(scene, game_state.players)
        return RenderJob(message.get("turn", 0), scene, prompt, negative,
                         self.config.base_seed + self._counter + len(self.queue),
                         event_id=message.get("event_id"), check=scene_check(scene, game_state.players),
                         figures=figures or None, inpaint=inpaint, refine_prompt=refine_prompt)

    def _on_pace(self, turn: int, used: int) -> bool:
        """Obrazy rozłożone równomiernie na planowaną długość sesji (bez planu - bez ograniczenia)."""
        planned = self.config.planned_turns
        if planned <= 0:
            return True
        budget = self.config.max_images - self.config.reserved_images()
        allowed = -(-budget * (turn + 1) // planned)   # zaokrąglenie w górę
        return used < allowed

    @staticmethod
    def _character_info(game_state) -> str:
        """Postacie z klasą i ekwipunkiem - reżyser sceny dawał Arinowi miecz i shurikeny."""
        parts = []
        for p in getattr(game_state, "players", []):
            persona = getattr(p, "persona", {}) or {}
            items = ", ".join(getattr(p, "inventory", []) or [])
            details = "; ".join(x for x in (persona.get("class", ""), f"items: {items}" if items else "") if x)
            gender = GENDER_EN.get(persona.get("gender", ""), "")
            details = "; ".join(x for x in (gender, details) if x)
            parts.append(f"{p.name} ({details})" if details else p.name)
        return ", ".join(parts)

    @staticmethod
    def _genders(game_state) -> dict[str, str]:
        return {p.name: (getattr(p, "persona", {}) or {}).get("gender", "")
                for p in getattr(game_state, "players", [])}

    @staticmethod
    def _enemy_groups(game_state) -> list[tuple[str, int]]:
        """Liczba żywych wrogów każdego rodzaju (do nagłówka kompozycji i sprawdzania obrazu)."""
        counts: dict[str, int] = {}
        for npc in getattr(game_state, "active_npcs", []) or []:
            kind = getattr(npc, "kind", "")
            if getattr(npc, "hostile", False) and getattr(npc, "active", True) and kind in ENEMY_NOUNS:
                counts[kind] = counts.get(kind, 0) + 1
        return list(counts.items())

    @staticmethod
    def _weapons(game_state) -> dict[str, str]:
        """Angielska nazwa najlepszej broni z ekwipunku każdej postaci (do poprawiania opisu akcji)."""
        result = {}
        for p in getattr(game_state, "players", []):
            item, _ = pick_weapon(list(getattr(p, "inventory", []) or []))
            lowered = item.lower()
            result[p.name] = next((en for pl, en in WEAPONS_EN.items() if pl in lowered), "")
        return result

    @staticmethod
    def _enemies(game_state) -> list[tuple[str, str]]:
        """
        Wrogowie bieżącego starcia z angielskim opisem wyglądu. Liczba w opisie dotyczy żywych wrogów;
        rodzaj, którego wszyscy przedstawiciele właśnie padli, jest opisany jako pokonany.
        """
        seen: dict[str, str] = {}
        npcs = [n for n in getattr(game_state, "active_npcs", []) or [] if getattr(n, "hostile", False)]
        for npc in npcs:
            kind = getattr(npc, "kind", "")
            if kind not in ENEMY_VISUALS or kind in seen:
                continue
            alive = sum(1 for n in npcs if getattr(n, "kind", "") == kind and getattr(n, "active", True))
            if alive == 0:
                seen[kind] = f"a slain {ENEMY_NOUNS.get(kind, (kind,))[0]} lying on the ground"
            elif alive > 1 and kind in ENEMY_VISUALS_PLURAL:
                seen[kind] = f"{NUMBER_WORDS.get(alive, 'several')} {ENEMY_VISUALS_PLURAL[kind]}"
            else:
                seen[kind] = ENEMY_VISUALS[kind]
        return list(seen.items())

    def flush(self) -> list[Path]:
        """Renderuje zakolejkowane sceny (tryb deferred)."""
        paths = [self._render(job) for job in self.queue]
        self.queue.clear()
        return paths

    def close(self) -> Path | None:
        """Kończy sesję: renderuje zaległe sceny, zwalnia model i buduje galerię HTML."""
        if not self.config.enabled:
            return None
        self.flush()
        self.generator.unload()
        self.make_item_icons()
        self.picker.free()
        return self.gallery.build_html()

    def make_item_icons(self) -> list[Path]:
        """Dorabia ikonki przedmiotów, które pojawiły się w sesji, a nie ma ich jeszcze w bibliotece."""
        if not self.config.item_icons or not self.items_seen:
            return []
        from .item_icons import ItemIconLibrary

        try:
            evaluator = getattr(self.picker, "evaluator", None)
            return ItemIconLibrary(self.config.item_icon_dir).generate(
                list(self.items_seen), self.config.icon_model_id, picker=evaluator)
        except Exception as exc:   # brak modelu albo pamięci nie może zatrzymać końca sesji
            logger.warning("Nie udało się wygenerować ikon przedmiotów: %s", exc)
            return []

    # ------------------------------------------------------------------
    def _render(self, job: RenderJob) -> Path:
        if self.config.unload_ollama:
            for model in dict.fromkeys([self.config.ollama_model, *self.config.ollama_extra_models]):
                release_ollama(self.config.ollama_base_url, model)

        seeds = [job.seed + k * CANDIDATE_SEED_STEP for k in range(self.config.candidates)]
        extra = {"figures": job.figures} if job.figures else {}
        if job.inpaint:
            extra["inpaint"] = job.inpaint

        def render(seed):
            return self.generator.generate(job.prompt, job.negative_prompt, seed=seed, **extra)

        images = [render(s) for s in seeds]
        best, selection = 0, {}
        if len(images) > 1 and job.check is not None:
            try:
                best, scores = self.picker.pick(images, job.check)
                # Gdy żaden wariant nie ma właściwej liczby postaci (np. bohaterowie narysowani jako szkielety),
                # dokładamy kolejne, aż detektor znajdzie zgodny albo skończy się limit wariantów.
                while (scores[best].get("penalty", scores[best].get("missing_or_extra", 0)) > 0
                       and len(images) < self.config.max_candidates):
                    seeds.append(job.seed + len(images) * CANDIDATE_SEED_STEP)
                    images.append(render(seeds[-1]))
                    best, scores = self.picker.pick(images, job.check)
                selection = {"seeds": seeds, "chosen": best, "scores": scores}
            except Exception as exc:   # brak modelu oceny nie może zatrzymać zapisu ilustracji
                logger.warning("Nie udało się ocenić wariantów obrazu: %s", exc)
        image = images[best]
        refine = {}
        if self.config.refine:
            try:
                prompt, negative = job.refine_prompt or (job.prompt, job.negative_prompt)
                image = self.generator.refine(image, prompt, negative, job.figures, seed=seeds[best])
                refine = {"model": self.config.refiner_model, "prompt": prompt, "scale": self.config.refine_scale,
                          "strength": self.config.refine_strength, "detail_strength": self.config.detail_strength}
            except Exception as exc:   # brak modelu albo pamięci - zapisujemy obraz bez doszlifowania
                logger.warning("Nie udało się doszlifować obrazu: %s", exc)
        record = ImageRecord(
            index=self._counter,
            turn=job.turn,
            prompt=job.prompt,
            negative_prompt=job.negative_prompt,
            seed=seeds[best],
            selection=selection,
            layout=[{"phrase": f.phrase, "box": [round(v, 3) for v in f.box], "kind": f.kind}
                    for f in job.figures or []],
            refine=refine,
            model_id=self.config.model_id,
            loras=list(self.config.lora_paths),
            scene=job.scene.to_dict(),
            event_id=job.event_id,
        )
        self._counter += 1
        path = self.gallery.save(image, record)
        logger.info("Zapisano ilustrację: %s", path)
        return path

    def _ensure_tokenizer(self) -> None:
        """Ładuje sam tokenizator CLIP (lekki) do dokładnego liczenia tokenów promptu."""
        if self._tokenizer_ready:
            return
        self._tokenizer_ready = True
        try:
            from transformers import CLIPTokenizer

            self.builder.tokenizer = CLIPTokenizer.from_pretrained(self.config.model_id, subfolder="tokenizer")
        except Exception as exc:
            logger.warning("Brak tokenizatora CLIP, używam szacunku: %s", exc)
