import argparse
import faulthandler
import os
import random
import sys
import traceback
import webbrowser
from dotenv import load_dotenv
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.ollama import OllamaEmbedding
from src.orchestrator import GameOrchestrator
from src.game_state.game_state import GameVibe
from src.game_state.party import DEFAULT_PLAYERS, PLAYER_PRESETS, select_party
from src.game_state.scenario import DEFAULT_SCENARIO, list_scenarios
from src.image_gen import ImageGenConfig
from src.session import GameConsole, SessionLog, SessionRecorder
from src.session.pdf import html_to_pdf

load_dotenv()

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
OLLAMA_EMBEDDING_MODEL = os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text")
OLLAMA_CONTEXT_WINDOW = int(os.getenv("OLLAMA_CONTEXT_WINDOW", "8192"))
OLLAMA_MAX_TOKENS = int(os.getenv("OLLAMA_MAX_TOKENS", "800"))
MAX_PLAYERS = len(PLAYER_PRESETS)


def parse_args():
    parser = argparse.ArgumentParser(description="RPGGame - AI vs AI Game Engine")
    parser.add_argument("--illustrate", choices=["off", "inline", "deferred"], default=None,
                        help="Generowanie ilustracji: inline (od razu) lub deferred (po sesji, oszczędza VRAM)")
    parser.add_argument("--lora", action="append", default=None,
                        help="Ścieżka do wag LoRA (można podać wielokrotnie)")
    parser.add_argument("--turns", type=int, default=10, help="Maksymalna liczba tur")
    parser.add_argument("--no-open", action="store_true",
                        help="Nie otwieraj raportu sesji w przeglądarce po zakończeniu gry")
    parser.add_argument("--open-gallery", action="store_true",
                        help="(przestarzałe) raport sesji z ilustracjami otwiera się domyślnie")
    parser.add_argument("--no-pdf", action="store_true",
                        help="Nie zapisuj raportu sesji do PDF (domyślnie session.pdf obok session.html)")
    parser.add_argument("--plain", action="store_true",
                        help="Zwykły tekst w terminalu zamiast kolorowych paneli")
    parser.add_argument("--gm-model", default=None, help="Model Ollama dla Mistrza Gry (domyślnie OLLAMA_MODEL)")
    parser.add_argument("--player-model", nargs="+", default=None,
                        help="Model(e) Ollama dla graczy: jeden dla wszystkich albo po jednym na gracza "
                             "(kolejność: Arin Theron Lyra Brom)")
    parser.add_argument("--keep-journal", action="store_true",
                        help="Nie archiwizuj dziennika z poprzedniej sesji, dopisuj do niego")
    parser.add_argument("--vibe", choices=[v.value for v in GameVibe], default=GameVibe.BALANCED.value,
                        help="Styl rozgrywki (wpływa na prompt GM, trudność startową i liczbę wrogów)")
    parser.add_argument("--scenario", default=DEFAULT_SCENARIO,
                        help=f"Scenariusz z data/scenarios (dostępne: {', '.join(list_scenarios()) or 'brak'})")
    parser.add_argument("--list-scenarios", action="store_true", help="Wypisz dostępne scenariusze i zakończ")
    parser.add_argument("--players", type=int, default=DEFAULT_PLAYERS, choices=range(1, MAX_PLAYERS + 1),
                        metavar=f"1-{MAX_PLAYERS}", help="Liczba graczy AI")
    parser.add_argument("--random-party", action="store_true",
                        help="Losowy skład drużyny (--players postaci spośród wszystkich; powtarzalny z --seed)")
    parser.add_argument("--party", nargs="+", default=None, metavar="IMIĘ",
                        help=f"Wybrane postacie, np. --party Lyra Brom "
                             f"(dostępne: {', '.join(p['persona']['name'] for p in PLAYER_PRESETS)})")
    parser.add_argument("--seed", type=int, default=None, help="Ziarno rzutów kośćmi (powtarzalna mechanika)")
    parser.add_argument("--debug-hang", type=int, default=0, metavar="SEKUNDY",
                        help="Po zakończeniu gry zrzuć stosy wątków, jeśli proces nie zakończy się w tym czasie")
    return parser.parse_args()


def main():
    # Przy przekierowaniu do potoku Windows używa cp1250, który nie koduje emoji.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args()
    if args.list_scenarios:
        print("\n".join(list_scenarios()))
        return

    def make_llm(model: str) -> Ollama:
        # Okno kontekstu ustawiamy jawnie: bez tego qwen2.5/mistral dostają 32k tokenów, a ich bufor
        # kontekstu nie mieści się w 6 GB VRAM (prompty gry mają najwyżej ~3 tys. tokenów).
        # num_predict ogranicza długość odpowiedzi: qwen2.5 potrafił wpaść w pętlę i generować aż do
        # przekroczenia czasu zapytania (najdłuższe potrzebne odpowiedzi to ~400 tokenów).
        return Ollama(model=model, base_url=OLLAMA_BASE_URL, request_timeout=300.0,
                      context_window=OLLAMA_CONTEXT_WINDOW,
                      additional_kwargs={"num_predict": OLLAMA_MAX_TOKENS})

    try:
        # Losowanie składu ma własny generator, żeby nie przesuwać rzutów kośćmi z tym samym --seed.
        party_rng = random.Random(f"party-{args.seed}" if args.seed is not None else None) if args.random_party else None
        party = select_party(args.players, names=args.party, rng=party_rng)
    except ValueError as exc:
        sys.exit(str(exc))
    num_players = len(party)

    llm = make_llm(OLLAMA_MODEL)
    gm_llm = make_llm(args.gm_model) if args.gm_model else None
    player_llms = None
    if args.player_model:
        models = args.player_model * num_players if len(args.player_model) == 1 else args.player_model
        player_llms = [make_llm(m) for m in models]
    embed_model = OllamaEmbedding(
        model_name=OLLAMA_EMBEDDING_MODEL, 
        base_url=OLLAMA_BASE_URL
    )

    image_config = ImageGenConfig()
    if args.illustrate is not None:
        image_config.mode = args.illustrate
    if args.lora:
        image_config.lora_paths = args.lora
    image_config.planned_turns = args.turns   # ilustracje rozłożone na całą sesję
    used_models = [args.gm_model, *(args.player_model or [])]
    image_config.ollama_extra_models = [m for m in dict.fromkeys(used_models) if m and m != OLLAMA_MODEL]

    # Każda sesja ma własny folder w outputs/sessions/: zdarzenia, raport HTML i ilustracje.
    recorder = SessionRecorder(name=args.scenario, meta={"models": {
        "gm": args.gm_model or OLLAMA_MODEL,
        "players": args.player_model or [OLLAMA_MODEL],
    }})
    image_config.output_dir = str(recorder.images_dir)
    log = SessionLog(GameConsole(fancy=False if args.plain else None), recorder)

    orchestrator = GameOrchestrator(
        llm=llm, 
        embed_model=embed_model, 
        vibe=args.vibe,
        scenario=args.scenario,
        num_players=num_players,
        party=party,
        image_config=image_config,
        gm_llm=gm_llm,
        player_llms=player_llms,
        new_session=not args.keep_journal,
        seed=args.seed,
        log=log,
    )

    status = "interrupted"
    finished = False
    try:
        orchestrator.start_adventure()
        status = orchestrator.run_session(max_turns=args.turns)
        log.emit("ending", orchestrator.get_ending(), turn=orchestrator.game_state.current_turn, outcome=status)
        pending = len(orchestrator.illustrator.queue) if orchestrator.illustrator else 0
        if pending:
            # Tylko w terminalu - w raporcie zamiast komunikatu będą same ilustracje.
            log.console.show({"type": "system", "text": f"Generuję ilustracje do raportu ({pending})…"})
        try:
            orchestrator.finish_illustrations()
        except Exception as exc:  # np. brak PyTorch w tym środowisku - nie psujemy zakończenia gry
            print(f"\nNie udało się wygenerować ilustracji: {exc!r}")
            print("Uruchom grę w środowisku z PyTorch (np. .venv) albo użyj --illustrate off.")
        finished = True
    finally:
        # Raport powstaje także po przerwaniu gry (Ctrl+C) albo błędzie.
        report = log.finish(status)
        print(f"\nRaport sesji:    {report.resolve().as_uri()}")
        if not args.no_pdf:
            try:
                print(f"PDF:             {html_to_pdf(report).as_uri()}")
            except Exception as exc:  # brak Edge/Chrome nie może zepsuć zakończenia gry
                print(f"PDF pominięty:   {exc}")
        print(f"Wszystkie sesje: {recorder.index_path.resolve().as_uri()}")
        print("W przeglądarce:  python -m src.session   (spis sesji: python -m src.session --all)")
    if finished and not args.no_open:
        webbrowser.open(report.resolve().as_uri())

    if args.debug_hang:
        # Jeśli proces nie zakończy się w tym czasie, stosy wszystkich wątków trafią na stderr (diagnoza zawieszeń).
        faulthandler.dump_traceback_later(args.debug_hang, exit=False)


def run_from_launcher_window() -> None:
    """
    Gra uruchomiona z okna startowego ma własne okno konsoli (RPGGAME_PAUSE=1): po końcu gry albo błędzie
    czekamy na Enter, żeby wynik, linki do raportu i ewentualny błąd nie zniknęły razem z oknem.
    """
    try:
        main()
    except (Exception, KeyboardInterrupt):
        traceback.print_exc()
    input("\nNaciśnij Enter, aby zamknąć to okno…")


if __name__ == "__main__":
    if os.getenv("RPGGAME_PAUSE") == "1":
        run_from_launcher_window()
    else:
        main()

