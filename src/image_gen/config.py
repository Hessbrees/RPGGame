import os
from dataclasses import dataclass, field


# Identyfikatory modeli na Hugging Face Hub.
SD15_MODEL_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"
SD_TURBO_MODEL_ID = "stabilityai/sd-turbo"
CLIP_MODEL_ID = "openai/clip-vit-base-patch32"
GLIGEN_MODEL_ID = "masterful/gligen-1-4-generation-text-box"
INPAINT_MODEL_ID = "stable-diffusion-v1-5/stable-diffusion-inpainting"
DINO_MODEL_ID = "facebook/dinov2-small"
# Dopracowany checkpoint SD 1.5: wagi dla GLIGEN i model doszlifowania (porównanie wariantów 2026-12-07).
DREAMSHAPER_MODEL_ID = "Lykon/dreamshaper-8"
OPENPOSE_CONTROLNET_ID = "lllyasviel/control_v11p_sd15_openpose"

# Modele destylowane (Turbo) nie używają classifier-free guidance.
TURBO_MARKERS = ("turbo", "lcm", "lightning")


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class ImageGenConfig:
    """Konfiguracja generowania ilustracji. Wartości domyślne pochodzą ze zmiennych środowiskowych."""

    # Tryb: "off" | "inline" (obraz zaraz po zdarzeniu) | "deferred" (kolejka, render po sesji)
    mode: str = field(default_factory=lambda: os.getenv("IMAGE_GEN_MODE", "off"))

    model_id: str = field(default_factory=lambda: os.getenv("IMAGE_MODEL_ID", SD15_MODEL_ID))
    lora_paths: list[str] = field(
        default_factory=lambda: [p for p in os.getenv("IMAGE_LORA_PATHS", "").split(";") if p]
    )
    lora_scale: float = field(default_factory=lambda: float(os.getenv("IMAGE_LORA_SCALE", "0.8")))

    width: int = field(default_factory=lambda: int(os.getenv("IMAGE_WIDTH", "512")))
    height: int = field(default_factory=lambda: int(os.getenv("IMAGE_HEIGHT", "512")))
    steps: int = field(default_factory=lambda: int(os.getenv("IMAGE_STEPS", "25")))
    guidance_scale: float = field(default_factory=lambda: float(os.getenv("IMAGE_GUIDANCE", "7.0")))
    base_seed: int = field(default_factory=lambda: int(os.getenv("IMAGE_SEED", "42")))
    # Liczba wariantów każdej sceny (różne seedy); zapisywany jest najlepszy według CLIP (selection.py).
    candidates: int = field(default_factory=lambda: max(1, int(os.getenv("IMAGE_CANDIDATES", "3"))))
    # Górny limit wariantów: gdy detektor nie znajdzie wariantu ze zgodną liczbą postaci, dokładane są kolejne.
    max_candidates: int = field(default_factory=lambda: int(os.getenv("IMAGE_MAX_CANDIDATES", "6")))
    # Układ kadru: "gligen" - każda postać we własnej ramce (StableDiffusionGLIGENPipeline), "none" - sam prompt.
    layout: str = field(default_factory=lambda: os.getenv("IMAGE_LAYOUT", "gligen"))
    gligen_model_id: str = field(default_factory=lambda: os.getenv("IMAGE_GLIGEN_MODEL_ID", GLIGEN_MODEL_ID))
    # Checkpoint SD 1.x, którego wagi UNetu i VAE zastępują w GLIGEN bazowe SD 1.4 (warstwy ramek GLIGEN
    # zostają). Pusty - czyste SD 1.4, które rysowało płaskie tło i postacie jak czarne sylwetki.
    gligen_unet_model_id: str = field(default_factory=lambda: os.getenv("IMAGE_GLIGEN_UNET", DREAMSHAPER_MODEL_ID))
    # Jak długo (ułamek kroków) GLIGEN pilnuje ramek; potem zwykłe odszumianie poprawia spójność obrazu.
    gligen_beta: float = field(default_factory=lambda: float(os.getenv("IMAGE_GLIGEN_BETA", "0.6")))
    # Wybór wariantu: "detector" (OWLv2 liczy postacie) albo "clip" (podobieństwo do opisu).
    picker: str = field(default_factory=lambda: os.getenv("IMAGE_PICKER", "detector"))
    # Drugi przebieg: obszar wrogów przemalowany osobnym promptem (SD 1.5, inpainting), żeby wygląd wrogów
    # i bohaterów się nie mieszał (GLIGEN rysował cztery szkielety albo czterech zakapturzonych ludzi).
    enemy_inpaint: bool = field(default_factory=lambda: _env_bool("IMAGE_ENEMY_INPAINT", True))
    inpaint_strength: float = field(default_factory=lambda: float(os.getenv("IMAGE_INPAINT_STRENGTH", "1.0")))
    # Model wytrenowany do inpaintingu (UNet widzi maskę i otoczenie); pobierany jest tylko UNet, reszta
    # (VAE, enkoder tekstu) pochodzi z SD 1.5. Pusta wartość - zwykły UNet SD 1.5 (słabiej wstawia postać w ramkę).
    inpaint_model_id: str = field(default_factory=lambda: os.getenv("IMAGE_INPAINT_MODEL_ID", INPAINT_MODEL_ID))
    # Tylko wrogowie, których wygląd mieszał się z bohaterami. Gobliny, wilk, troll i widmo wychodzą lepiej
    # w jednym przebiegu GLIGEN - zwykły SD 1.5 słabo wstawia całą postać w wąską ramkę.
    inpaint_kinds: list[str] = field(default_factory=lambda: [
        k.strip() for k in os.getenv("IMAGE_INPAINT_KINDS", "szkielet").split(",") if k.strip()])

    # Doszlifowanie wybranego wariantu (tylko jego - liczba postaci jest już sprawdzona): obraz powiększony
    # i przemalowany img2img z niską siłą ("hires fix"), potem każda ramka postaci osobno w większej
    # rozdzielczości z własnym opisem. W 512x512 postać miała ~100 px szerokości - twarze i dłonie były papką.
    refine: bool = field(default_factory=lambda: _env_bool("IMAGE_REFINE", True))
    # Model img2img doszlifowania; pusty - ten sam co IMAGE_MODEL_ID. Lepszy checkpoint SD 1.5 (np. DreamShaper)
    # poprawia tu wygląd całego obrazu bez zmiany kompozycji z GLIGEN.
    refine_model_id: str = field(default_factory=lambda: os.getenv("IMAGE_REFINE_MODEL_ID", DREAMSHAPER_MODEL_ID))
    refine_scale: float = field(default_factory=lambda: float(os.getenv("IMAGE_REFINE_SCALE", "2.0")))
    refine_strength: float = field(default_factory=lambda: float(os.getenv("IMAGE_REFINE_STRENGTH", "0.45")))
    detail_strength: float = field(default_factory=lambda: float(os.getenv("IMAGE_DETAIL_STRENGTH", "0.5")))
    # Wrogowie mocniej: DreamShaper w GLIGEN rysował gobliny i trolla jak ludzi - przy 0.4 tak zostawało.
    enemy_detail_strength: float = field(
        default_factory=lambda: float(os.getenv("IMAGE_ENEMY_DETAIL_STRENGTH", "0.6")))
    # Pozy z opisu tury (poses.py) wymuszane przez ControlNet OpenPose: "off", "refine" (przemalowanie całości),
    # "detail" (przebieg na każdą postać) albo "both". Przy pozie siła przemalowania jest wyższa (pose_strength,
    # pose_detail_strength) - inaczej sylwetka z GLIGEN zostaje, a szkielet nie ma jak jej zmienić.
    pose_control: str = field(default_factory=lambda: os.getenv("IMAGE_POSE", "refine"))
    controlnet_model_id: str = field(default_factory=lambda: os.getenv("IMAGE_CONTROLNET_ID", OPENPOSE_CONTROLNET_ID))
    pose_strength: float = field(default_factory=lambda: float(os.getenv("IMAGE_POSE_STRENGTH", "0.65")))
    pose_detail_strength: float = field(default_factory=lambda: float(os.getenv("IMAGE_POSE_DETAIL_STRENGTH", "0.65")))
    pose_scale: float = field(default_factory=lambda: float(os.getenv("IMAGE_POSE_SCALE", "1.0")))
    # Dłuższy bok wycinka postaci podczas przebiegu na ramkę (px).
    detail_size: int = field(default_factory=lambda: int(os.getenv("IMAGE_DETAIL_SIZE", "768")))

    output_dir: str = field(default_factory=lambda: os.getenv("IMAGE_OUTPUT_DIR", "./outputs/images"))
    # Ikonki przedmiotów z ekwipunku do raportu sesji (item_icons.py): na koniec sesji brakujące ikony są
    # dorabiane modelem icon_model_id do wspólnej biblioteki (każda ikona powstaje raz).
    item_icons: bool = field(default_factory=lambda: _env_bool("IMAGE_ITEM_ICONS", True))
    item_icon_dir: str = field(default_factory=lambda: os.getenv("IMAGE_ITEM_ICON_DIR", "assets/items"))
    icon_model_id: str = field(default_factory=lambda: os.getenv("IMAGE_ICON_MODEL_ID", DREAMSHAPER_MODEL_ID))

    # Filtr ważności: obraz powstaje tylko dla scen o ocenie >= progu (skala 1-5).
    importance_threshold: int = field(default_factory=lambda: int(os.getenv("IMAGE_IMPORTANCE_THRESHOLD", "4")))
    min_turn_gap: int = 1  # minimalna liczba tur między kolejnymi obrazami
    max_images: int = field(default_factory=lambda: int(os.getenv("IMAGE_MAX_IMAGES", "20")))
    # Planowana długość sesji (tury). Gdy > 0, obrazy są rozkładane równomiernie na całą grę -
    # wcześniej limit wyczerpywał się w 2/3 sesji i finał z bossem nie miał ani jednej ilustracji.
    planned_turns: int = 0
    # Tyle obrazów zostaje w rezerwie na sceny priorytetowe (pojawienie się wrogów), max. 1/4 limitu.
    priority_reserve: int = 3

    def reserved_images(self) -> int:
        return min(self.priority_reserve, self.max_images // 4)

    # Zwalnianie VRAM (6 GB): Ollama i model dyfuzyjny nie mogą być ładowane jednocześnie.
    unload_ollama: bool = field(default_factory=lambda: _env_bool("IMAGE_UNLOAD_OLLAMA", True))
    ollama_base_url: str = field(default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"))
    ollama_model: str = field(default_factory=lambda: os.getenv("OLLAMA_MODEL", "qwen2.5:7b"))
    # Dodatkowe modele Ollama (np. osobny model GM/graczy), które też trzeba wyładować przed renderowaniem.
    ollama_extra_models: list[str] = field(default_factory=list)

    @property
    def enabled(self) -> bool:
        return self.mode in {"inline", "deferred"}

    @property
    def refiner_model(self) -> str:
        return self.refine_model_id or self.model_id

    @property
    def is_turbo(self) -> bool:
        return any(marker in self.model_id.lower() for marker in TURBO_MARKERS)

    def effective_steps(self) -> int:
        return min(self.steps, 4) if self.is_turbo else self.steps

    def effective_guidance(self) -> float:
        return 0.0 if self.is_turbo else self.guidance_scale
