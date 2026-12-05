import argparse
import faulthandler
import os
import sys
import webbrowser
from pathlib import Path
from dotenv import load_dotenv
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.ollama import OllamaEmbedding
from src.orchestrator import GameOrchestrator
from src.game_state.game_state import GameVibe
from src.game_state.scenario import DEFAULT_SCENARIO, list_scenarios
from src.image_gen import ImageGenConfig

load_dotenv()

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3")
OLLAMA_EMBEDDING_MODEL = os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text")
MAX_PLAYERS = 2


def parse_args():
    parser = argparse.ArgumentParser(description="RPGGame - AI vs AI Game Engine")
    parser.add_argument("--illustrate", choices=["off", "inline", "deferred"], default=None,
                        help="Generowanie ilustracji: inline (od razu) lub deferred (po sesji, oszczędza VRAM)")
    parser.add_argument("--lora", action="append", default=None,
                        help="Ścieżka do wag LoRA (można podać wielokrotnie)")
    parser.add_argument("--turns", type=int, default=10, help="Maksymalna liczba tur")
    parser.add_argument("--open-gallery", action="store_true",
                        help="Po sesji otwórz galerię ilustracji w domyślnej przeglądarce")
    parser.add_argument("--gm-model", default=None, help="Model Ollama dla Mistrza Gry (domyślnie OLLAMA_MODEL)")
    parser.add_argument("--player-model", nargs="+", default=None,
                        help="Model(e) Ollama dla graczy: jeden dla wszystkich albo po jednym na gracza (Arin Theron)")
    parser.add_argument("--keep-journal", action="store_true",
                        help="Nie archiwizuj dziennika z poprzedniej sesji, dopisuj do niego")
    parser.add_argument("--vibe", choices=[v.value for v in GameVibe], default=GameVibe.BALANCED.value,
                        help="Styl rozgrywki (wpływa na prompt GM, trudność startową i liczbę wrogów)")
    parser.add_argument("--scenario", default=DEFAULT_SCENARIO,
                        help=f"Scenariusz z data/scenarios (dostępne: {', '.join(list_scenarios()) or 'brak'})")
    parser.add_argument("--list-scenarios", action="store_true", help="Wypisz dostępne scenariusze i zakończ")
    parser.add_argument("--players", type=int, default=MAX_PLAYERS, choices=range(1, MAX_PLAYERS + 1),
                        metavar=f"1-{MAX_PLAYERS}", help="Liczba graczy AI")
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
    print("=== RPGGame - AI vs AI Game Engine ===\n")
    print(f"🎭 {args.players} Graczy AI + Mistrz Gry")
    print("🤖 Arin (złodziej)" + (" + Theron (wojownik)" if args.players > 1 else "") + "\n")

    def make_llm(model: str) -> Ollama:
        return Ollama(model=model, base_url=OLLAMA_BASE_URL, request_timeout=300.0)

    llm = make_llm(OLLAMA_MODEL)
    gm_llm = make_llm(args.gm_model) if args.gm_model else None
    player_llms = None
    if args.player_model:
        models = args.player_model * args.players if len(args.player_model) == 1 else args.player_model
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
    used_models = [args.gm_model, *(args.player_model or [])]
    image_config.ollama_extra_models = [m for m in dict.fromkeys(used_models) if m and m != OLLAMA_MODEL]

    orchestrator = GameOrchestrator(
        llm=llm, 
        embed_model=embed_model, 
        vibe=args.vibe,
        scenario=args.scenario,
        num_players=args.players,
        image_config=image_config,
        gm_llm=gm_llm,
        player_llms=player_llms,
        new_session=not args.keep_journal,
        seed=args.seed,
    )

    # GM rozpoczyna przygodę
    print("\n" + "="*60)
    print(f"Scenariusz: {orchestrator.scenario.name} | styl: {args.vibe}")
    intro = orchestrator.start_adventure()
    print(f"GM: {intro}")
    print("="*60 + "\n")

    orchestrator.run_session(max_turns=args.turns)

    # Zakończenie
    print("\n" + "="*60)
    print("Koniec gry!")
    print(orchestrator.get_ending())
    print("="*60)

    gallery = None
    try:
        gallery = orchestrator.finish_illustrations()
    except Exception as exc:  # np. brak PyTorch w tym środowisku - nie psujemy zakończenia gry
        print(f"\nNie udało się wygenerować ilustracji: {exc!r}")
        print("Uruchom grę w środowisku z PyTorch (np. .venv) albo użyj --illustrate off.")
    if gallery:
        print(f"\nGaleria ilustracji: {gallery}")
        if args.open_gallery:
            webbrowser.open(Path(gallery).resolve().as_uri())

    if args.debug_hang:
        # Jeśli proces nie zakończy się w tym czasie, stosy wszystkich wątków trafią na stderr (diagnoza zawieszeń).
        faulthandler.dump_traceback_later(args.debug_hang, exit=False)


if __name__ == "__main__":
    main()

