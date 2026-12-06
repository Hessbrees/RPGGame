import gc
import logging

from .config import ImageGenConfig
from .prompt_builder import WEIGHTED, plain_prompt, weighted_segments

logger = logging.getLogger(__name__)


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

    def _generate_gligen(self, prompt: str, negative_prompt: str, generator, figures) -> "Image":
        self.load_gligen()
        return self.gligen(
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
    def generate(self, prompt: str, negative_prompt: str = "", seed: int | None = None, figures=None):
        """
        Generuje pojedynczy obraz (PIL.Image). Ten sam seed i prompt dają ten sam wynik.
        `figures` (layout.Figure: opis + ramka) włączają GLIGEN - każda postać we własnej ramce.
        """
        import torch

        seed = self.config.base_seed if seed is None else seed
        generator = torch.Generator(device="cpu").manual_seed(seed)
        if figures and self.config.layout == "gligen":
            try:
                return self._generate_gligen(prompt, negative_prompt, generator, figures)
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
