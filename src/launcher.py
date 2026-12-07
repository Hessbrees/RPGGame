"""
Okno startowe RPGGame: parametry sesji wybierane w formularzu zamiast w linii poleceń.

Gra startuje w osobnym oknie konsoli (kolorowy terminal), a okno startowe zostaje otwarte,
żeby można było zajrzeć do raportów albo rozpocząć kolejną sesję. Ostatnie ustawienia są zapamiętywane.
"""
import json
import os
import subprocess
import sys
import urllib.request
import webbrowser
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

from src.game_state.game_state import GameVibe
from src.game_state.party import DEFAULT_PLAYERS, PLAYER_PRESETS
from src.game_state.scenario import DEFAULT_SCENARIO, list_scenarios, load_scenario

PROJECT_DIR = Path(__file__).resolve().parent.parent
SETTINGS_FILE = PROJECT_DIR / ".launcher_settings.json"
SESSIONS_DIR = PROJECT_DIR / "outputs" / "sessions"

VIBE_LABELS = {
    GameVibe.BALANCED.value: "zrównoważona – mix akcji i narracji",
    GameVibe.CALM.value: "spokojna – narracyjna, mniej wrogów",
    GameVibe.HARD.value: "trudna – surowe konsekwencje, więcej wrogów",
    GameVibe.CHAOTIC.value: "chaotyczna – losowe zdarzenia",
}
ILLUSTRATE_LABELS = {
    "": "jak w ustawieniach (.env)",
    "off": "bez ilustracji",
    "deferred": "po sesji (oszczędza VRAM)",
    "inline": "w trakcie gry",
}
MAX_TURNS = 50


def _env(name: str, default: str) -> str:
    """Wartość z .env bez ładowania python-dotenv w oknie (prosty parser KEY=VALUE)."""
    if os.getenv(name):
        return os.environ[name]
    env_file = PROJECT_DIR / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8", errors="replace").splitlines():
            key, sep, value = line.partition("=")
            if sep and key.strip() == name:
                return value.split("#", 1)[0].strip().strip("\"'") or default
    return default


def default_model() -> str:
    return _env("OLLAMA_MODEL", "qwen2.5:7b")


@dataclass
class LaunchSettings:
    """Parametry sesji wybrane w oknie startowym (odpowiadają opcjom main.py)."""

    scenario: str = DEFAULT_SCENARIO
    vibe: str = GameVibe.BALANCED.value
    turns: int = 10
    players: int = DEFAULT_PLAYERS
    gm_model: str = ""                                    # "" = OLLAMA_MODEL
    player_models: list[str] = field(default_factory=list)  # po jednym na gracza, "" = OLLAMA_MODEL
    illustrate: str = ""                                  # "" = IMAGE_GEN_MODE z .env
    seed: str = ""                                        # "" = losowe rzuty
    open_report: bool = True
    pdf: bool = True
    keep_journal: bool = False
    plain: bool = False

    @classmethod
    def load(cls, path: Path = SETTINGS_FILE) -> "LaunchSettings":
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return cls()
        known = {f.name for f in fields(cls)}
        settings = cls(**{k: v for k, v in data.items() if k in known})
        return settings.normalized()

    def save(self, path: Path = SETTINGS_FILE) -> None:
        Path(path).write_text(json.dumps(asdict(self), ensure_ascii=False, indent=2), encoding="utf-8")

    def normalized(self) -> "LaunchSettings":
        """Poprawia wartości spoza zakresu (np. ręcznie edytowany plik ustawień)."""
        scenarios = list_scenarios()
        if self.scenario not in scenarios:
            self.scenario = DEFAULT_SCENARIO if DEFAULT_SCENARIO in scenarios else (scenarios or [DEFAULT_SCENARIO])[0]
        if self.vibe not in VIBE_LABELS:
            self.vibe = GameVibe.BALANCED.value
        if self.illustrate not in ILLUSTRATE_LABELS:
            self.illustrate = ""
        self.turns = max(1, min(MAX_TURNS, int(self.turns)))
        self.players = max(1, min(len(PLAYER_PRESETS), int(self.players)))
        return self


def validate(settings: LaunchSettings) -> list[str]:
    """Błędy formularza (pusta lista = można startować)."""
    errors = []
    if settings.seed.strip() and not settings.seed.strip().lstrip("-").isdigit():
        errors.append("Ziarno kości musi być liczbą całkowitą (albo puste = losowe rzuty).")
    if not 1 <= settings.turns <= MAX_TURNS:
        errors.append(f"Liczba tur musi być od 1 do {MAX_TURNS}.")
    return errors


def build_args(settings: LaunchSettings, base_model: str | None = None) -> list[str]:
    """Argumenty main.py odpowiadające ustawieniom (pomija te, które są domyślne)."""
    base_model = base_model or default_model()
    args = ["--scenario", settings.scenario, "--vibe", settings.vibe,
            "--turns", str(settings.turns), "--players", str(settings.players)]
    if settings.gm_model and settings.gm_model != base_model:
        args += ["--gm-model", settings.gm_model]
    models = [(m or base_model) for m in settings.player_models[: settings.players]]
    models += [base_model] * (settings.players - len(models))
    if any(m != base_model for m in models):
        args += ["--player-model", *models]
    if settings.illustrate:
        args += ["--illustrate", settings.illustrate]
    if settings.seed.strip():
        args += ["--seed", settings.seed.strip()]
    if not settings.open_report:
        args.append("--no-open")
    if not settings.pdf:
        args.append("--no-pdf")
    if settings.keep_journal:
        args.append("--keep-journal")
    if settings.plain:
        args.append("--plain")
    return args


def console_python() -> str:
    """Interpreter z konsolą: okno startowe działa pod pythonw.exe, a gra potrzebuje python.exe."""
    exe = Path(sys.executable)
    if exe.name.lower() == "pythonw.exe" and (exe.parent / "python.exe").exists():
        return str(exe.parent / "python.exe")
    return str(exe)


def start_game(settings: LaunchSettings) -> subprocess.Popen:
    """Uruchamia main.py w nowym oknie konsoli; po grze okno czeka na Enter (RPGGAME_PAUSE)."""
    cmd = [console_python(), str(PROJECT_DIR / "main.py"), *build_args(settings)]
    env = {**os.environ, "RPGGAME_PAUSE": "1", "PYTHONIOENCODING": "utf-8"}
    kwargs = {"cwd": str(PROJECT_DIR), "env": env}
    if os.name == "nt":
        kwargs["creationflags"] = subprocess.CREATE_NEW_CONSOLE
    return subprocess.Popen(cmd, **kwargs)


def fetch_models(base_url: str | None = None, timeout: float = 2.0) -> list[str] | None:
    """Modele czatu dostępne w Ollamie (bez modeli embeddingów); None, gdy Ollama nie odpowiada."""
    base_url = (base_url or _env("OLLAMA_BASE_URL", "http://localhost:11434")).rstrip("/")
    try:
        with urllib.request.urlopen(f"{base_url}/api/tags", timeout=timeout) as response:
            data = json.load(response)
    except (OSError, ValueError):
        return None
    names = [m.get("name", "") for m in data.get("models", [])]
    return sorted({n.removesuffix(":latest") for n in names if n and "embed" not in n})


def latest_report() -> Path | None:
    reports = sorted(SESSIONS_DIR.glob("*/session.html"), key=lambda p: p.parent.name)
    return reports[-1] if reports else None


# ----------------------------------------------------------------------
# Okno (tkinter)
# ----------------------------------------------------------------------

def run() -> None:
    import tkinter as tk
    from tkinter import messagebox, ttk

    if os.name == "nt":
        try:  # ostre okno przy skalowaniu ekranu (125%, 150%)
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except (AttributeError, OSError):
            pass

    settings = LaunchSettings.load()
    base_model = default_model()
    models = fetch_models()
    model_choices = sorted(set((models or []) + [base_model]))

    root = tk.Tk()
    root.title("RPGGame – nowa sesja")
    root.resizable(False, False)
    style = ttk.Style(root)
    if "vista" in style.theme_names():
        style.theme_use("vista")
    style.configure("Title.TLabel", font=("Segoe UI", 15, "bold"))
    style.configure("Hint.TLabel", foreground="#6b6156")
    style.configure("Warn.TLabel", foreground="#a33")
    style.configure("Cmd.TLabel", font=("Consolas", 8), foreground="#6b6156")

    frame = ttk.Frame(root, padding=16)
    frame.grid(sticky="nsew")
    ttk.Label(frame, text="RPGGame – nowa sesja", style="Title.TLabel").grid(row=0, column=0, columnspan=2, sticky="w")
    ttk.Label(frame, text="Wybierz parametry i kliknij „Rozpocznij grę”. Gra otworzy się w osobnym oknie.",
              style="Hint.TLabel").grid(row=1, column=0, columnspan=2, sticky="w", pady=(0, 8))

    def section(row: int, title: str) -> ttk.LabelFrame:
        box = ttk.LabelFrame(frame, text=title, padding=(10, 6))
        box.grid(row=row, column=0, columnspan=2, sticky="ew", pady=4)
        box.columnconfigure(1, weight=1)
        return box

    def labeled(box, row: int, label: str, widget, hint: str = "", stretch: bool = True):
        ttk.Label(box, text=label).grid(row=row, column=0, sticky="w", padx=(0, 10), pady=3)
        widget.grid(row=row, column=1, sticky="ew" if stretch else "w", pady=3)
        if hint:
            ttk.Label(box, text=hint, style="Hint.TLabel").grid(row=row, column=2, sticky="w", padx=(8, 0))
        return widget

    # --- Przygoda ---
    adventure = section(2, "Przygoda")
    scenario_names = {}
    for slug in list_scenarios():
        try:
            scenario_names[slug] = load_scenario(slug).name
        except Exception:
            scenario_names[slug] = slug
    scenario_by_label = {f"{name}": slug for slug, name in scenario_names.items()}
    scenario_var = tk.StringVar(value=scenario_names.get(settings.scenario, settings.scenario))
    labeled(adventure, 0, "Scenariusz", ttk.Combobox(adventure, textvariable=scenario_var, state="readonly",
                                                     values=list(scenario_by_label), width=34))
    vibe_by_label = {label: value for value, label in VIBE_LABELS.items()}
    vibe_var = tk.StringVar(value=VIBE_LABELS[settings.vibe])
    labeled(adventure, 1, "Styl rozgrywki", ttk.Combobox(adventure, textvariable=vibe_var, state="readonly",
                                                         values=list(vibe_by_label), width=34))
    turns_var = tk.IntVar(value=settings.turns)
    labeled(adventure, 2, "Liczba tur", ttk.Spinbox(adventure, from_=1, to=MAX_TURNS, textvariable=turns_var, width=6),
            "1 tura ≈ 1,5–2 min na modelu 7–8B", stretch=False)
    players_var = tk.IntVar(value=settings.players)
    labeled(adventure, 3, "Liczba graczy", ttk.Spinbox(adventure, from_=1, to=len(PLAYER_PRESETS),
                                                       textvariable=players_var, width=6), stretch=False)

    # --- Modele ---
    llm_box = section(3, "Modele (Ollama)")
    gm_var = tk.StringVar(value=settings.gm_model or base_model)
    labeled(llm_box, 0, "Mistrz Gry", ttk.Combobox(llm_box, textvariable=gm_var, values=model_choices, width=24))
    player_vars, player_boxes = [], []
    for i, preset in enumerate(PLAYER_PRESETS):
        persona = preset["persona"]
        chosen = settings.player_models[i] if i < len(settings.player_models) and settings.player_models[i] else base_model
        var = tk.StringVar(value=chosen)
        box = labeled(llm_box, i + 1, f"{persona['name']} ({persona['class']})",
                      ttk.Combobox(llm_box, textvariable=var, values=model_choices, width=24))
        player_vars.append(var)
        player_boxes.append(box)
    if models is None:
        ttk.Label(llm_box, text="Ollama nie odpowiada – uruchom ją przed startem gry.", style="Warn.TLabel").grid(
            row=len(PLAYER_PRESETS) + 1, column=0, columnspan=3, sticky="w", pady=(4, 0))

    # --- Ilustracje i kości ---
    extras = section(4, "Ilustracje i kości")
    env_mode = _env("IMAGE_GEN_MODE", "off")
    illustrate_labels = dict(ILLUSTRATE_LABELS)
    illustrate_labels[""] = f"jak w ustawieniach (.env: {env_mode})"
    illustrate_by_label = {label: value for value, label in illustrate_labels.items()}
    illustrate_var = tk.StringVar(value=illustrate_labels[settings.illustrate])
    labeled(extras, 0, "Ilustracje", ttk.Combobox(extras, textvariable=illustrate_var, state="readonly",
                                                  values=list(illustrate_by_label), width=34))
    seed_var = tk.StringVar(value=settings.seed)
    labeled(extras, 1, "Ziarno kości", ttk.Entry(extras, textvariable=seed_var, width=10),
            "puste = losowe, liczba = powtarzalne rzuty", stretch=False)

    # --- Po grze ---
    after = section(5, "Opcje")
    open_var = tk.BooleanVar(value=settings.open_report)
    pdf_var = tk.BooleanVar(value=settings.pdf)
    journal_var = tk.BooleanVar(value=settings.keep_journal)
    plain_var = tk.BooleanVar(value=settings.plain)
    for row, (text, var) in enumerate([
        ("Otwórz raport w przeglądarce po grze", open_var),
        ("Zapisz raport do PDF", pdf_var),
        ("Kontynuuj dziennik poprzedniej sesji (zamiast nowej kroniki)", journal_var),
        ("Zwykły tekst w terminalu (bez kolorowych paneli)", plain_var),
    ]):
        ttk.Checkbutton(after, text=text, variable=var).grid(row=row, column=0, columnspan=3, sticky="w", pady=1)

    command_var = tk.StringVar()
    ttk.Label(frame, textvariable=command_var, style="Cmd.TLabel", wraplength=520, justify="left").grid(
        row=6, column=0, columnspan=2, sticky="w", pady=(8, 0))
    status_var = tk.StringVar()
    ttk.Label(frame, textvariable=status_var, style="Hint.TLabel", wraplength=520).grid(
        row=7, column=0, columnspan=2, sticky="w", pady=(2, 0))

    def current() -> LaunchSettings:
        try:
            turns = int(turns_var.get())
        except (tk.TclError, ValueError):
            turns = 0
        try:
            players = int(players_var.get())
        except (tk.TclError, ValueError):
            players = 1
        return LaunchSettings(
            scenario=scenario_by_label.get(scenario_var.get(), settings.scenario),
            vibe=vibe_by_label.get(vibe_var.get(), GameVibe.BALANCED.value),
            turns=turns,
            players=max(1, min(len(PLAYER_PRESETS), players)),
            gm_model=gm_var.get().strip(),
            player_models=[v.get().strip() for v in player_vars],
            illustrate=illustrate_by_label.get(illustrate_var.get(), ""),
            seed=seed_var.get().strip(),
            open_report=open_var.get(),
            pdf=pdf_var.get(),
            keep_journal=journal_var.get(),
            plain=plain_var.get(),
        )

    def refresh(*_):
        s = current()
        for i, box in enumerate(player_boxes):
            box.configure(state="normal" if i < s.players else "disabled")
        command_var.set("python main.py " + " ".join(build_args(s, base_model)) if s.turns else "")

    for var in (scenario_var, vibe_var, turns_var, players_var, gm_var, illustrate_var, seed_var,
                open_var, pdf_var, journal_var, plain_var, *player_vars):
        var.trace_add("write", refresh)
    refresh()

    def on_start():
        s = current()
        errors = validate(s)
        if errors:
            messagebox.showerror("RPGGame", "\n".join(errors), parent=root)
            return
        s.save()
        try:
            start_game(s)
        except OSError as exc:
            messagebox.showerror("RPGGame", f"Nie udało się uruchomić gry:\n{exc}", parent=root)
            return
        status_var.set(f"Gra „{scenario_names.get(s.scenario, s.scenario)}” wystartowała w osobnym oknie "
                       f"({s.turns} tur). Raport pojawi się w outputs/sessions.")

    def open_path(path: Path | None, missing: str):
        if path is None or not path.exists():
            messagebox.showinfo("RPGGame", missing, parent=root)
            return
        webbrowser.open(path.resolve().as_uri())

    buttons = ttk.Frame(frame)
    buttons.grid(row=8, column=0, columnspan=2, sticky="ew", pady=(12, 0))
    ttk.Button(buttons, text="Rozpocznij grę", command=on_start).pack(side="left")
    ttk.Button(buttons, text="Ostatni raport",
               command=lambda: open_path(latest_report(), "Nie ma jeszcze żadnej rozegranej sesji.")).pack(side="left", padx=6)
    ttk.Button(buttons, text="Wszystkie sesje",
               command=lambda: open_path(SESSIONS_DIR / "index.html", "Nie ma jeszcze żadnej rozegranej sesji.")).pack(side="left")
    ttk.Button(buttons, text="Zamknij", command=root.destroy).pack(side="right")

    root.bind("<Return>", lambda _e: on_start())
    root.mainloop()


if __name__ == "__main__":
    run()
