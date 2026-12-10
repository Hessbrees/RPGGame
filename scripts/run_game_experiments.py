"""
Eksperyment: porównanie modeli LLM w rolach Mistrza Gry i gracza (cel pracy).

Każdy warunek to para `gm/player` (modele Ollama). Dla każdego warunku rozgrywane jest N gier z tymi samymi
ziarnami rzutów kośćmi, więc różnice między warunkami są sparowane po ziarnie. Domyślnie izoluje się rolę GM
(zmienia się tylko model GM) i rolę gracza (zmienia się tylko model graczy) względem warunku bazowego.

Metryki (z `GameOrchestrator.metrics`, dziennika akcji i transkryptu):
  - ukończenie gry (bez wyjątku) i wynik: victory / defeat / limit tur,
  - postęp: rozpoczęte i wygrane starcia, pokonani wrogowie (gdy gry kończą się limitem tur),
  - zgodność narracji GM z wynikiem rzutów z kodu (`mechanics_contradiction_rate`; niższa = lepiej),
  - błędy formatu: nieczytelny JSON arbitra i klasyfikatora akcji, odfiltrowane zrzuty stanu przez GM,
  - dyscyplina graczy: próby ataku na sojuszników i użycia przedmiotów, których nie mają,
  - język (udział angielskich słów) i powtórzenia w transkrypcie,
  - czas: średni czas odpowiedzi GM i czas całej gry.
Różnice względem warunku bazowego: bootstrap sparowany po ziarnach (95% CI).

Każda gra zapisuje transkrypt i metryki w osobnym pliku, więc skrypt jest wznawialny. Gry używają własnego
dziennika kroniki (nie ruszają data/chronicle).

Przykład:
  python -m scripts.run_game_experiments --out outputs/game_experiments/main --games 5
  python -m scripts.run_game_experiments --conditions llama3/llama3 qwen2.5:7b/llama3 --games 3 --turns 8
"""
import argparse
import contextlib
import csv
import json
import os
import re
import statistics
import sys
import time
import traceback
from pathlib import Path

from dotenv import load_dotenv

from src.image_gen.evaluation import paired_difference, summarize
from src.orchestrator.transcript_metrics import transcript_metrics

load_dotenv()

DEFAULT_CONDITIONS = [
    "llama3/llama3",
    "qwen2.5:7b/llama3",
    "mistral/llama3",
    "llama3/qwen2.5:7b",
    "llama3/mistral",
]
# metryka -> (opis, czy wyższa wartość jest lepsza)
METRICS = {
    "completed": ("ukończone gry", True),
    "victory": ("zwycięstwo", True),
    "partial": ("połowiczny sukces", True),
    "defeat": ("porażka", False),
    "turns": ("liczba tur", True),
    "encounters_started": ("rozpoczęte starcia", True),
    "encounters_won": ("wygrane starcia", True),
    "enemies_defeated": ("pokonani wrogowie", True),
    "contradiction": ("narracja przeczy rzutom", False),
    "intent_failures": ("błędy JSON klasyfikatora akcji (na akcję)", False),
    "arbiter_failures": ("błędy JSON arbitra (na akcję)", False),
    "state_dumps": ("zrzuty stanu w narracji GM (na wiadomość)", False),
    "pvp_attempts": ("ataki na sojuszników (na akcję)", False),
    "invalid_items": ("użycie nieposiadanych przedmiotów (na akcję)", False),
    "english_gm": ("angielskie słowa w narracji GM", False),
    "english_players": ("angielskie słowa u graczy", False),
    "repeated_sentences": ("powtórzone zdania", False),
    "invented_rolls_gm": ("zmyślone rzuty w narracji GM", False),
    "invented_rolls_players": ("zmyślone rzuty u graczy", False),
    "gm_latency_s": ("średni czas odpowiedzi GM [s]", False),
    "game_minutes": ("czas gry [min]", False),
}


def log(msg: str) -> None:
    print(msg, flush=True)


def safe(name: str) -> str:
    return re.sub(r"[^\w.-]+", "_", name)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--conditions", nargs="+", default=DEFAULT_CONDITIONS,
                   help="Pary gm/player, np. qwen2.5:7b/llama3 (model GM / model obu graczy). Pierwszy warunek jest bazowy.")
    p.add_argument("--games", type=int, default=5, help="Liczba gier na warunek (ziarna kości: --seed-start + i).")
    p.add_argument("--seed-start", type=int, default=100)
    p.add_argument("--turns", type=int, default=12)
    p.add_argument("--scenario", default="las_szeptow")
    p.add_argument("--vibe", default="zrównoważona")
    p.add_argument("--out", default="outputs/game_experiments/main")
    p.add_argument("--ollama-url", default=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"))
    p.add_argument("--embed-model", default=os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text"))
    p.add_argument("--summarize-only", action="store_true", help="Tylko zbierz wyniki zapisanych gier.")
    return p.parse_args()


def split_condition(condition: str) -> tuple[str, str]:
    gm, _, player = condition.rpartition("/")
    if not gm:
        sys.exit(f"Warunek '{condition}' musi mieć postać gm/player")
    return gm, player


class TimedLLM:
    """Opakowanie LLM mierzące łączny czas i liczbę wywołań."""

    def __init__(self, llm):
        self.llm = llm
        self.seconds = 0.0
        self.calls = 0

    def complete(self, prompt):
        start = time.perf_counter()
        try:
            return self.llm.complete(prompt)
        finally:
            self.seconds += time.perf_counter() - start
            self.calls += 1


def per_action(count: float, actions: int) -> float:
    return count / actions if actions else 0.0


def game_record(orchestrator, outcome: str, elapsed: float, gm_llm: TimedLLM, player_llms: list[TimedLLM]) -> dict:
    metrics = orchestrator.metrics
    gm = orchestrator.game_master
    actions = max(metrics.player_actions, 1)
    gm_messages = max(sum(1 for m in orchestrator.message_history if m.get("speaker") == "GM"), 1)
    text = transcript_metrics(orchestrator.message_history, orchestrator.action_log)
    return {
        "completed": 1.0,
        "victory": float(outcome == "victory"),
        "partial": float(outcome == "partial"),
        "defeat": float(outcome == "defeat"),
        "outcome": outcome,
        "turns": orchestrator.game_state.current_turn,
        "contradiction": text["mechanics_contradiction_rate"],
        "intent_failures": per_action(gm.stats["intent_parse_failures"], actions),
        "arbiter_failures": per_action(gm.stats["arbiter_parse_failures"], actions),
        "state_dumps": gm.stats["state_dumps_stripped"] / gm_messages,
        "pvp_attempts": per_action(metrics.pvp_blocked, actions),
        "invalid_items": per_action(metrics.invalid_item_uses, actions),
        "english_gm": text["english_ratio_gm"],
        "english_players": text["english_ratio_players"],
        "repeated_sentences": text["repeated_sentence_rate"],
        "invented_rolls_gm": text["invented_rolls_gm"],
        "invented_rolls_players": text["invented_rolls_players"],
        "gm_latency_s": statistics.fmean(gm.latencies) if gm.latencies else 0.0,
        "game_minutes": elapsed / 60,
        "gm_calls": gm_llm.calls,
        "player_calls": sum(p.calls for p in player_llms),
        "mechanics": metrics.to_dict(),
    }


def run_game(args, condition: str, seed: int, game_dir: Path, embed_model) -> dict:
    from llama_index.llms.ollama import Ollama

    from src.orchestrator import GameOrchestrator
    from src.rags.chronicle_rag import ChronicleRAG

    gm_model, player_model = split_condition(condition)

    def make(model: str) -> TimedLLM:
        return TimedLLM(Ollama(model=model, base_url=args.ollama_url, request_timeout=300.0))

    gm_raw = Ollama(model=gm_model, base_url=args.ollama_url, request_timeout=300.0)
    gm_llm = TimedLLM(gm_raw)
    player_llms = [make(player_model), make(player_model)]

    # Własny dziennik gry, żeby eksperyment nie ruszał data/chronicle.
    journal_dir = game_dir / f"chronicle_s{seed}"
    journal_dir.mkdir(parents=True, exist_ok=True)
    ChronicleRAG.DATA_DIR = str(journal_dir)
    ChronicleRAG.JOURNAL_FILE = str(journal_dir / "journal.json")

    start = time.perf_counter()
    transcript = game_dir / f"s{seed}_transcript.txt"
    with open(transcript, "w", encoding="utf-8") as stream, contextlib.redirect_stdout(stream):
        orchestrator = GameOrchestrator(
            llm=gm_raw, embed_model=embed_model, vibe=args.vibe, scenario=args.scenario, num_players=2,
            gm_llm=gm_llm, player_llms=player_llms, new_session=True, seed=seed,
        )
        orchestrator.start_adventure()  # wstęp wypisuje SessionLog
        outcome = orchestrator.run_session(max_turns=args.turns)
    record = game_record(orchestrator, outcome, time.perf_counter() - start, gm_llm, player_llms)
    record["actions"] = orchestrator.action_log
    return record


def run_all(args, out: Path) -> None:
    from llama_index.embeddings.ollama import OllamaEmbedding

    from src.image_gen.image_generator import release_ollama

    embed_model = OllamaEmbedding(model_name=args.embed_model, base_url=args.ollama_url)
    for condition in args.conditions:
        game_dir = out / "games" / safe(condition)
        game_dir.mkdir(parents=True, exist_ok=True)
        for i in range(args.games):
            seed = args.seed_start + i
            result_path = game_dir / f"s{seed}.json"
            if result_path.exists():
                continue
            log(f"[gra] {condition} seed={seed}")
            try:
                record = run_game(args, condition, seed, game_dir, embed_model)
            except Exception:
                record = {"completed": 0.0, "error": traceback.format_exc(limit=5)}
                log(f"  BŁĄD: {record['error'].splitlines()[-1]}")
            record.update(condition=condition, seed=seed)
            result_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        for model in dict.fromkeys(split_condition(condition)):
            release_ollama(args.ollama_url, model)


def load_results(out: Path, conditions: list[str]) -> dict[str, dict[int, dict]]:
    results: dict[str, dict[int, dict]] = {}
    for condition in conditions:
        game_dir = out / "games" / safe(condition)
        runs = {}
        for path in sorted(game_dir.glob("s*.json")):
            record = json.loads(path.read_text(encoding="utf-8"))
            runs[record["seed"]] = record
        results[condition] = runs
    return results


def metric_value(run: dict, metric: str) -> float | None:
    """Wartość metryki z zapisu gry; liczniki postępu (starcia, wrogowie) są brane z `mechanics`,
    więc działają także dla gier zapisanych, zanim trafiły do METRICS."""
    if run.get(metric) is not None:
        return run[metric]
    value = (run.get("mechanics") or {}).get(metric)
    return float(value) if isinstance(value, (int, float)) else None


def metric_values(runs: dict[int, dict], metric: str) -> dict[int, float]:
    values = {s: metric_value(r, metric) for s, r in runs.items()}
    return {s: v for s, v in values.items() if v is not None}


def summarize_results(results: dict[str, dict[int, dict]], conditions: list[str]) -> dict:
    table = {}
    for condition in conditions:
        runs = results.get(condition, {})
        table[condition] = {m: summarize(list(metric_values(runs, m).values())) for m in METRICS}
        table[condition]["n_games"] = len(runs)
    comparisons = []
    base = conditions[0]
    for condition in conditions[1:]:
        for metric in METRICS:
            a, b = metric_values(results.get(condition, {}), metric), metric_values(results.get(base, {}), metric)
            seeds = sorted(set(a) & set(b))
            if len(seeds) < 2:
                continue
            diff = paired_difference([a[s] for s in seeds], [b[s] for s in seeds])
            comparisons.append({"condition": condition, "baseline": base, "metric": metric, "n_pairs": len(seeds), **diff})
    return {"conditions": table, "comparisons": comparisons}


def fmt(stats: dict) -> str:
    if not stats or stats.get("mean") is None:
        return "-"
    lo, hi = stats["ci95"]
    return f"{stats['mean']:.3f} [{lo:.3f}, {hi:.3f}]"


def render_markdown(summary: dict, conditions: list[str]) -> str:
    lines = ["# Porównanie modeli w rolach GM i gracza", "",
             f"Warunek bazowy: `{conditions[0]}` (format `gm/player`). Średnia z gier i 95% CI (bootstrap).", ""]
    lines += ["| Warunek | gry | " + " | ".join(label for label, _ in METRICS.values()) + " |",
              "|---|---|" + "---|" * len(METRICS)]
    for condition in conditions:
        row = summary["conditions"][condition]
        lines.append(f"| {condition} | {row['n_games']} | " + " | ".join(fmt(row[m]) for m in METRICS) + " |")
    lines += ["", "## Różnice względem warunku bazowego (sparowane po ziarnie kości)", "",
              "| Warunek | metryka | pary | różnica [95% CI] | istotne | lepiej? |", "|---|---|---|---|---|---|"]
    for c in summary["comparisons"]:
        better = "-"
        if c["significant"]:
            higher_is_better = METRICS[c["metric"]][1]
            better = "tak" if (c["mean"] > 0) == higher_is_better else "nie"
        lo, hi = c["ci95"]
        lines.append(f"| {c['condition']} | {METRICS[c['metric']][0]} | {c['n_pairs']} | "
                     f"{c['mean']:+.3f} [{lo:+.3f}, {hi:+.3f}] | {'tak' if c['significant'] else 'nie'} | {better} |")
    lines += ["", "Uwaga: LLM nie jest ziarnowany, więc parowanie po ziarnie kości redukuje tylko część szumu; "
              "wnioski wymagają kilkunastu gier na warunek."]
    return "\n".join(lines) + "\n"


def write_outputs(out: Path, results, conditions) -> None:
    summary = summarize_results(results, conditions)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "summary.md").write_text(render_markdown(summary, conditions), encoding="utf-8")
    with open(out / "results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["condition", "seed", "outcome", *METRICS])
        for condition in conditions:
            for seed, run in sorted(results.get(condition, {}).items()):
                writer.writerow([condition, seed, run.get("outcome", "error"), *(metric_value(run, m) for m in METRICS)])
    log(f"Gotowe: {out / 'summary.md'}")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), ensure_ascii=False, indent=2), encoding="utf-8")
    if not args.summarize_only:
        run_all(args, out)
    write_outputs(out, load_results(out, args.conditions), args.conditions)


if __name__ == "__main__":
    main()
