import gc
import logging

from .config import ImageGenConfig
from .prompt_builder import WEIGHTED, detail_prompt, plain_prompt, weighted_segments

logger = logging.getLogger(__name__)

# Wycinek wokół ramki postaci przy przebiegu na postać: zapas w poziomie (ułamek szerokości ramki z każdej
# strony) i w pionie (ułamek wysokości obrazu), a szerokość co najmniej połowa wysokości - model widzi otoczenie
# i nie rysuje postaci rozciągniętej na wąskim pasku.
CROP_PAD_X = 0.35
CROP_PAD_Y = 0.04
CROP_MIN_ASPECT = 0.5
# Maska wklejenia: ramka z małym zapasem (ułamek wycinka), brzeg rozmyty, żeby nie było szwu.
PASTE_MARGIN = 0.04
# Przebieg na postać czasem zamieniał tło ramki w jasny panel (szkielet jak plansza anatomiczna na białym
# tle). Gdy ramka po nim jaśnieje bardziej niż o tyle (0-255, średnia jasność), zostaje wersja sprzed niego.
BACKDROP_JUMP = 40


def backdrop_changed(before, after, box) -> bool:
    """Czy obszar `box` (piksele: x0, y0, x1, y1) obrazu `after` jest dużo jaśniejszy niż w `before`."""
    from PIL import ImageStat

    def brightness(image):
        return ImageStat.Stat(image.crop(box).convert("L")).mean[0]

    return brightness(after) - brightness(before) > BACKDROP_JUMP


def _round8(value: float) -> int:
    return max(8, int(round(value / 8)) * 8)


def figure_crop(box, width: int, height: int) -> tuple[int, int, int, int]:
    """Wycinek obrazu (piksele: x0, y0, x1, y1) z postacią z ramki `box` (0-1) i jej najbliższym otoczeniem."""
    x0, y0, x1, y1 = box
    pad = (x1 - x0) * CROP_PAD_X
    cx0, cx1 = (x0 - pad) * width, (x1 + pad) * width
    cy0, cy1 = (y0 - CROP_PAD_Y) * height, (y1 + CROP_PAD_Y) * height
    missing = CROP_MIN_ASPECT * (cy1 - cy0) - (cx1 - cx0)
    if missing > 0:
        cx0, cx1 = cx0 - missing / 2, cx1 + missing / 2
    # Przy krawędzi obrazu wycinek jest przesuwany do środka, a nie obcinany (zostaje ta sama szerokość).
    if cx0 < 0:
        cx0, cx1 = 0, cx1 - cx0
    if cx1 > width:
        cx0, cx1 = cx0 - (cx1 - width), width
    return (max(0, int(cx0)), max(0, int(cy0)), min(width, int(round(cx1))), min(height, int(round(cy1))))


def release_ollama(base_url: str, model: str) -> None:
    """Wyładowuje model z Ollamy (keep_alive=0), aby zwolnić VRAM przed generowaniem obrazu."""
    try:
        import ollama

        ollama.Client(host=base_url).generate(model=model, prompt="", keep_alive=0)
    except Exception as exc:  # Ollama może nie być uruchomiona – to nie jest błąd krytyczny.
        logger.warning("Nie udało się zwolnić modelu Ollama: %s", exc)


class ImageGenerator:
    """
    Opakowanie na potok dyfuzyjny (diffusers) z obsługą adapterów LoRA.
    Model jest ładowany leniwie i może być zwolniony z pamięci (unload), żeby współdzielić
    6 GB VRAM z modelem językowym.
    """

    def __init__(self, config: ImageGenConfig):
        self.config = config
        self.pipe = None
        self.gligen = None   # potok GLIGEN (ramki postaci), ładowany tylko przy IMAGE_LAYOUT=gligen
        self.inpainter = None   # SD 1.5 do przemalowania obszaru wrogów (dzieli wagi z self.pipe)
        self.refiner = None     # img2img doszlifowania wybranego wariantu (config.refiner_model)

    def load_gligen(self) -> None:
        """GLIGEN (SD 1.4 z warstwami ugruntowania w ramkach). LoRA stylu ładujemy, jeśli pasuje do UNetu."""
        if self.gligen is not None:
            return
        import torch
        from diffusers import DPMSolverMultistepScheduler, StableDiffusionGLIGENPipeline

        cuda = torch.cuda.is_available()
        pipe = StableDiffusionGLIGENPipeline.from_pretrained(
            self.config.gligen_model_id, dtype=torch.float16 if cuda else torch.float32,
            variant="fp16" if cuda else None, use_safetensors=False,
            safety_checker=None, feature_extractor=None, requires_safety_checker=False)
        pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
        if self.config.gligen_unet_model_id:
            self._transplant_gligen(pipe, self.config.gligen_unet_model_id, cuda)
        for i, path in enumerate(self.config.lora_paths):
            try:
                pipe.load_lora_weights(path, adapter_name=f"lora_{i}")
            except Exception as exc:
                logger.warning("LoRA %s nie pasuje do GLIGEN: %s", path, exc)
        if cuda:
            pipe.enable_model_cpu_offload()
            pipe.vae.enable_slicing()
        pipe.set_progress_bar_config(disable=True)
        self.gligen = pipe

    @staticmethod
    def _transplant_gligen(pipe, model_id: str, cuda: bool) -> None:
        """
        Wagi UNetu i VAE innego checkpointu SD 1.x w miejsce SD 1.4. Dopracowane checkpointy (DreamShaper)
        nie odchodzą daleko od bazy, więc warstwy GLIGEN (fuser, position_net) dalej trafiają w ramki.
        Enkoder tekstu zostaje z GLIGEN - z niego powstają osadzenia opisów ramek.
        """
        import torch
        from diffusers import AutoencoderKL, UNet2DConditionModel

        dtype = torch.float16 if cuda else torch.float32
        variant = "fp16" if cuda else None
        try:
            unet = UNet2DConditionModel.from_pretrained(model_id, subfolder="unet", dtype=dtype, variant=variant)
            vae = AutoencoderKL.from_pretrained(model_id, subfolder="vae", dtype=dtype, variant=variant)
        except (OSError, ValueError) as exc:
            logger.warning("Checkpoint %s niedostępny, GLIGEN zostaje na SD 1.4: %s", model_id, exc)
            return
        missing, unexpected = pipe.unet.load_state_dict(unet.state_dict(), strict=False)
        foreign = [k for k in missing if "fuser" not in k and "position_net" not in k]
        if foreign or unexpected:
            logger.warning("Checkpoint %s nie pasuje do UNetu GLIGEN (%d brakujących, %d nadmiarowych wag)",
                           model_id, len(foreign), len(unexpected))
        pipe.vae.load_state_dict(vae.state_dict())
        del unet, vae

    def _generate_gligen(self, prompt: str, negative_prompt: str, generator, figures, inpaint=None) -> "Image":
        self.load_gligen()
        image = self.gligen(
            prompt=plain_prompt(prompt),
            negative_prompt=negative_prompt,
            gligen_phrases=[f.phrase for f in figures],
            gligen_boxes=[list(f.box) for f in figures],
            gligen_scheduled_sampling_beta=self.config.gligen_beta,
            width=self.config.width,
            height=self.config.height,
            num_inference_steps=self.config.effective_steps(),
            guidance_scale=self.config.effective_guidance(),
            generator=generator,
        ).images[0]
        enemies = [f for f in figures if f.kind != "hero"]
        if inpaint and enemies and len(enemies) < len(figures):
            context, negative = inpaint
            for figure in enemies:   # każda ramka osobno: jeden wróg na ramkę
                image = self.inpaint_region(image, [figure.box], f"a single {figure.phrase}, {context}", negative,
                                            generator=generator)
        return image

    def inpaint_region(self, image, boxes, prompt: str, negative_prompt: str, generator=None):
        """Przemalowuje obszar ramek (wrogów) osobnym promptem; brzeg maski jest rozmyty, żeby nie było szwu."""
        from PIL import Image, ImageDraw, ImageFilter

        if self.inpainter is None:
            self.inpainter = self._load_inpainter()
        width, height = image.size
        mask = Image.new("L", image.size, 0)
        draw = ImageDraw.Draw(mask)
        margin = 0.03
        for x0, y0, x1, y1 in boxes:
            draw.rectangle([max(0.0, x0 - margin) * width, max(0.0, y0 - margin) * height,
                            min(1.0, x1 + margin) * width, min(1.0, y1 + margin) * height], fill=255)
        mask = mask.filter(ImageFilter.GaussianBlur(6))
        return self.inpainter(
            prompt=prompt, negative_prompt=negative_prompt, image=image, mask_image=mask,
            strength=self.config.inpaint_strength, width=width, height=height,
            num_inference_steps=self.config.effective_steps(), guidance_scale=self.config.effective_guidance(),
            generator=generator,
        ).images[0]

    def _load_inpainter(self):
        """
        Dedykowany UNet inpaintingu (9 kanałów wejścia: obraz, maska, zamaskowany obraz) z VAE i enkoderem SD 1.5.
        Bez niego (brak modelu offline albo IMAGE_INPAINT_MODEL_ID puste) - zwykły UNet SD 1.5 przez from_pipe.
        """
        import torch
        from diffusers import (AutoPipelineForInpainting, DPMSolverMultistepScheduler,
                               StableDiffusionInpaintPipeline, UNet2DConditionModel)

        pipe = None
        if self.config.inpaint_model_id:
            cuda = torch.cuda.is_available()
            dtype = torch.float16 if cuda else torch.float32
            try:
                unet = UNet2DConditionModel.from_pretrained(
                    self.config.inpaint_model_id, subfolder="unet", dtype=dtype, variant="fp16" if cuda else None)
                pipe = StableDiffusionInpaintPipeline.from_pretrained(
                    self.config.model_id, unet=unet, dtype=dtype, safety_checker=None,
                    feature_extractor=None, requires_safety_checker=False)
                pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
                if cuda:
                    pipe.enable_model_cpu_offload()
            except (OSError, ValueError) as exc:
                logger.warning("Model inpaintingu %s niedostępny, używam SD 1.5: %s",
                               self.config.inpaint_model_id, exc)
                pipe = None
        if pipe is None:
            self.load()
            pipe = AutoPipelineForInpainting.from_pipe(self.pipe)
        pipe.set_progress_bar_config(disable=True)
        return pipe

    # ------------------------------------------------------------------
    @property
    def uses_pose(self) -> bool:
        return self.config.pose_control in {"refine", "detail", "both"}

    def load_refiner(self) -> None:
        """
        Potok img2img doszlifowania. Z pozami (config.pose_control) - img2img z ControlNet OpenPose; przebiegi bez
        pozy dostają wtedy pustą mapę i zerową siłę sterowania, więc wystarcza jeden potok w pamięci.
        """
        if self.refiner is not None:
            return
        import torch
        from diffusers import DPMSolverMultistepScheduler, StableDiffusionImg2ImgPipeline

        cuda = torch.cuda.is_available()
        dtype = torch.float16 if cuda else torch.float32
        options = dict(dtype=dtype, safety_checker=None, feature_extractor=None, requires_safety_checker=False)
        cls = StableDiffusionImg2ImgPipeline
        if self.uses_pose:
            from diffusers import ControlNetModel, StableDiffusionControlNetImg2ImgPipeline

            try:
                options["controlnet"] = ControlNetModel.from_pretrained(
                    self.config.controlnet_model_id, dtype=dtype, variant="fp16" if cuda else None)
                cls = StableDiffusionControlNetImg2ImgPipeline
            except (OSError, ValueError) as exc:
                logger.warning("ControlNet %s niedostępny, doszlifowanie bez póz: %s",
                               self.config.controlnet_model_id, exc)
                self.config.pose_control = "off"
        pipe = None
        # Osobny checkpoint (np. DreamShaper) - pliki fp16 (połowa rozmiaru). SD 1.5 z cache bez wariantu,
        # żeby nie pobierać drugiej kopii wag.
        if cuda and self.config.refine_model_id and self.config.refine_model_id != self.config.model_id:
            try:
                pipe = cls.from_pretrained(self.config.refiner_model, variant="fp16", **options)
            except (OSError, ValueError):
                pipe = None
        if pipe is None:
            pipe = cls.from_pretrained(self.config.refiner_model, **options)
        # Algorytm wprost: DreamShaper ma w konfiguracji DEIS, który nie działa z final_sigmas_type="zero".
        pipe.scheduler = DPMSolverMultistepScheduler.from_config(
            pipe.scheduler.config, algorithm_type="dpmsolver++", use_karras_sigmas=True)
        names = []
        for i, path in enumerate(self.config.lora_paths):
            try:
                pipe.load_lora_weights(path, adapter_name=f"lora_{i}")
                names.append(f"lora_{i}")
            except Exception as exc:
                logger.warning("LoRA %s nie pasuje do modelu doszlifowania: %s", path, exc)
        if names:
            pipe.set_adapters(names, adapter_weights=[self.config.lora_scale] * len(names))
        if cuda:
            pipe.enable_model_cpu_offload()
            pipe.vae.enable_slicing()
        pipe.set_progress_bar_config(disable=True)
        self.refiner = pipe

    def _img2img(self, image, prompt: str, negative_prompt: str, strength: float, seed: int, control=None):
        import torch
        from PIL import Image

        turbo = any(m in self.config.refiner_model.lower() for m in ("turbo", "lcm", "lightning"))
        steps = min(self.config.steps, 4) if turbo else self.config.steps
        # Co najmniej jeden krok odszumiania przy niskiej sile (diffusers liczy kroki jako steps * strength).
        steps = max(steps, int(1 / max(strength, 1e-3)) + 1)
        extra = {}
        if self.uses_pose:   # potok z ControlNet wymaga mapy zawsze; bez pozy - pusta i bez wpływu
            extra = {"control_image": control if control is not None else Image.new("RGB", image.size, "black"),
                     "controlnet_conditioning_scale": self.config.pose_scale if control is not None else 0.0}
        return self.refiner(
            prompt=prompt, negative_prompt=None if turbo else negative_prompt, image=image, strength=strength,
            num_inference_steps=steps, guidance_scale=0.0 if turbo else self.config.guidance_scale,
            generator=torch.Generator(device="cpu").manual_seed(seed), **extra,
        ).images[0]

    def refine(self, image, prompt: str, negative_prompt: str, figures=None, seed: int | None = None):
        """
        Doszlifowanie gotowego obrazu bez zmiany kompozycji:
        1) powiększenie (refine_scale) i img2img całości z niską siłą - detale zamiast rozmytych plam,
        2) każda ramka postaci osobno: wycinek powiększony do detail_size, img2img z opisem tylko tej postaci,
           zmniejszony i wklejony z rozmytą maską (jak ADetailer). Twarze i sylwetki dostają ~4x więcej pikseli.
        Z pozami (pose_control) szkielety OpenPose z opisu tury sterują przemalowaniem z wyższą siłą, żeby
        postacie stojące na baczność dostały pozę czynności (łuk, cios, zasłona).
        """
        from PIL import Image, ImageDraw, ImageFilter

        from .poses import draw_pose_map

        self.load_refiner()
        seed = self.config.base_seed if seed is None else seed
        figures = list(figures or [])
        combat = any(f.kind != "hero" for f in figures)
        mode = self.config.pose_control
        if self.config.refine_scale > 1 and self.config.refine_strength > 0:
            size = (_round8(image.width * self.config.refine_scale), _round8(image.height * self.config.refine_scale))
            control, strength = None, self.config.refine_strength
            if mode in {"refine", "both"} and figures:
                pose_map, drawn = draw_pose_map(figures, size, combat)
                if drawn:
                    control, strength = pose_map, max(strength, self.config.pose_strength)
            image = self._img2img(image.resize(size, Image.LANCZOS), plain_prompt(prompt), negative_prompt,
                                  strength, seed, control)
        for k, figure in enumerate(figures):
            strength = self.config.detail_strength if figure.kind == "hero" else self.config.enemy_detail_strength
            if strength <= 0:
                continue
            x0, y0, x1, y1 = figure_crop(figure.box, image.width, image.height)
            crop = image.crop((x0, y0, x1, y1))
            scale = max(1.0, self.config.detail_size / max(crop.size))
            work = crop.resize((_round8(crop.width * scale), _round8(crop.height * scale)), Image.LANCZOS)
            control = None
            if mode in {"detail", "both"}:
                pose_map, drawn = draw_pose_map([figure], image.size, combat, region=(x0, y0, x1, y1))
                if drawn:
                    control = pose_map.resize(work.size, Image.NEAREST)
                    strength = max(strength, self.config.pose_detail_strength)
            text, negative = detail_prompt(figure)
            work = self._img2img(work, text, negative, strength, seed + 1 + k, control)
            work = work.resize(crop.size, Image.LANCZOS)

            # Maska: sama ramka postaci (plus mały zapas) - sąsiednie postacie w wycinku zostają nietknięte.
            # Z pozą ręce mogą wyjść poza ramkę (łuk, cios), więc maska jest szersza.
            bx0, by0, bx1, by1 = figure.box
            inside = (int(bx0 * image.width - x0), int(by0 * image.height - y0),
                      int(bx1 * image.width - x0), int(by1 * image.height - y0))
            if backdrop_changed(crop, work, inside):
                logger.warning("Przebieg na postać %s pominięty: ramka zrobiła się jasnym panelem", figure.kind)
                continue
            margin = PASTE_MARGIN * crop.width * (3 if control is not None else 1)
            mask = Image.new("L", crop.size, 0)
            ImageDraw.Draw(mask).rectangle(
                [bx0 * image.width - x0 - margin, by0 * image.height - y0 - margin,
                 bx1 * image.width - x0 + margin, by1 * image.height - y0 + margin], fill=255)
            mask = mask.filter(ImageFilter.GaussianBlur(max(3.0, margin / 2)))
            image.paste(Image.composite(work, crop, mask), (x0, y0))
        return image

    # ------------------------------------------------------------------
    def load(self) -> None:
        if self.pipe is not None:
            return

        import torch
        from diffusers import AutoPipelineForText2Image, DPMSolverMultistepScheduler

        cuda = torch.cuda.is_available()
        dtype = torch.float16 if cuda else torch.float32

        pipe = AutoPipelineForText2Image.from_pretrained(self.config.model_id, dtype=dtype)
        if not self.config.is_turbo:
            pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)

        adapter_names, adapter_weights = [], []
        for i, path in enumerate(self.config.lora_paths):
            name = f"lora_{i}"
            pipe.load_lora_weights(path, adapter_name=name)
            adapter_names.append(name)
            adapter_weights.append(self.config.lora_scale)
        if adapter_names:
            pipe.set_adapters(adapter_names, adapter_weights=adapter_weights)

        if cuda:
            pipe.enable_model_cpu_offload()
            pipe.vae.enable_slicing()
        pipe.set_progress_bar_config(disable=True)
        self.pipe = pipe

    def unload(self) -> None:
        """Zwalnia model i pamięć GPU."""
        self.pipe = None
        self.gligen = None
        self.inpainter = None
        self.refiner = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    @property
    def tokenizer(self):
        self.load()
        return self.pipe.tokenizer

    # ------------------------------------------------------------------
    def generate(self, prompt: str, negative_prompt: str = "", seed: int | None = None, figures=None,
                 inpaint: tuple[str, str] | None = None):
        """
        Generuje pojedynczy obraz (PIL.Image). Ten sam seed i prompt dają ten sam wynik.
        `figures` (layout.Figure: opis + ramka) włączają GLIGEN - każda postać we własnej ramce.
        `inpaint` (kontekst, negatyw) - drugi przebieg: ramki wrogów przemalowane po kolei ich własnym opisem.
        """
        import torch

        seed = self.config.base_seed if seed is None else seed
        generator = torch.Generator(device="cpu").manual_seed(seed)
        if figures and self.config.layout == "gligen":
            try:
                return self._generate_gligen(prompt, negative_prompt, generator, figures, inpaint)
            except (OSError, ImportError) as exc:   # brak modelu GLIGEN (offline) - zwykły potok
                logger.warning("GLIGEN niedostępny, generuję bez ramek: %s", exc)
                self.config.layout = "none"
                generator = torch.Generator(device="cpu").manual_seed(seed)
        self.load()

        kwargs = dict(
            width=self.config.width,
            height=self.config.height,
            num_inference_steps=self.config.effective_steps(),
            guidance_scale=self.config.effective_guidance(),
            generator=generator,
        )
        if WEIGHTED.search(prompt):
            kwargs["prompt_embeds"] = self.encode_weighted(prompt)
            if not self.config.is_turbo:
                kwargs["negative_prompt_embeds"] = self.encode_weighted(negative_prompt)
        else:
            kwargs["prompt"] = prompt
            if not self.config.is_turbo:
                kwargs["negative_prompt"] = negative_prompt

        return self.pipe(**kwargs).images[0]

    def encode_weighted(self, prompt: str):
        """
        Osadzenia tekstu z wagami fragmentów "(tekst:1.2)" (jak w AUTOMATIC1111): osadzenia tokenów
        fragmentu są mnożone przez wagę, a potem całość skalowana do pierwotnej średniej, żeby nie
        zmieniać ogólnej "siły" promptu. Bez dodatkowych bibliotek (compel).
        """
        import torch

        self.load()
        tokenizer, encoder = self.pipe.tokenizer, self.pipe.text_encoder
        ids, weights = [], []
        for text, weight in weighted_segments(prompt):
            piece = tokenizer(text, add_special_tokens=False)["input_ids"]
            ids += piece
            weights += [weight] * len(piece)
        limit = tokenizer.model_max_length - 2
        ids, weights = ids[:limit], weights[:limit]
        pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        filler = tokenizer.model_max_length - 2 - len(ids)
        ids = [tokenizer.bos_token_id, *ids, tokenizer.eos_token_id] + [pad] * filler
        weights = [1.0, *weights, 1.0] + [1.0] * filler

        device = self.pipe._execution_device
        with torch.no_grad():
            embeds = encoder(torch.tensor([ids], device=device))[0]
            scale = torch.tensor(weights, device=device, dtype=embeds.dtype).view(1, -1, 1)
            original_mean = embeds.float().mean()
            embeds = embeds * scale
            embeds = embeds * (original_mean / embeds.float().mean()).to(embeds.dtype)
        return embeds.to(dtype=encoder.dtype)
