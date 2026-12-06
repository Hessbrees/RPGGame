"""
Wykresy do opracowania: krzywe treningu LoRA, wyniki eksperymentu z ilustracjami i (opcjonalnie)
porównanie modeli w rolach GM i gracza. Czyta pliki z outputs/ i zapisuje PNG do outputs/figures/.

Przykład:
  python -m scripts.plot_results
  python -m scripts.plot_results --game-summary outputs/game_experiments/main/summary.json
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def read_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def smooth(values: list[float], window: int) -> list[float]:
    """Średnia krocząca (okno rośnie od początku serii)."""
    out = []
    for i in range(len(values)):
        chunk = values[max(0, i - window + 1): i + 1]
        out.append(sum(chunk) / len(chunk))
    return out


def plot_training(lora_dir: Path, out_dir: Path) -> list[Path]:
    saved = []
    train_path, eval_path = lora_dir / "train_log.csv", lora_dir / "eval_log.csv"
    if not train_path.exists():
        return saved
    train = read_csv(train_path)
    steps = [int(r["step"]) for r in train]
    loss = [float(r["loss"]) for r in train]
    evals = read_csv(eval_path) if eval_path.exists() else []

    fig, axes = plt.subplots(1, 2 if evals else 1, figsize=(11 if evals else 6, 4), squeeze=False)
    ax = axes[0][0]
    ax.plot(steps, loss, alpha=0.25, label="loss (surowy)")
    ax.plot(steps, smooth(loss, 50), label="loss (średnia krocząca, 50 kroków)")
    if evals:
        ax.plot([int(r["step"]) for r in evals], [float(r["val_loss"]) for r in evals], "o-", label="val_loss")
    ax.set_xlabel("krok")
    ax.set_ylabel("strata")
    ax.set_title("Trening LoRA: strata")
    ax.legend()
    if evals:
        ax2 = axes[0][1]
        ax2.plot([int(r["step"]) for r in evals], [float(r["clip_score"]) for r in evals], "o-", color="tab:green")
        ax2.set_xlabel("krok")
        ax2.set_ylabel("CLIP Score (walidacja)")
        ax2.set_title("Trening LoRA: CLIP Score")
    fig.tight_layout()
    path = out_dir / "lora_training.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return saved + [path]


def _bars_with_ci(ax, labels: list[str], stats: list[dict], title: str, ylabel: str) -> None:
    means = [s["mean"] for s in stats]
    errors = [[s["mean"] - s["ci95"][0] for s in stats], [s["ci95"][1] - s["mean"] for s in stats]]
    ax.bar(range(len(labels)), means, yerr=errors, capsize=3, color="tab:blue", alpha=0.8)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_title(title)
    ax.set_ylabel(ylabel)


def plot_image_experiment(summary_path: Path, out_dir: Path) -> list[Path]:
    if not summary_path.exists():
        return []
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    saved = []

    conditions = [c for c in summary["conditions"] if c["mean"] is not None]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    _bars_with_ci(ax, [f"{c['llm']}\n{c['ctx']}/{c['variant']}" for c in conditions], conditions,
                  "CLIP Score wg warunku (średnia po scenach, 95% CI)", "CLIP Score")
    fig.tight_layout()
    path = out_dir / "clip_score_conditions.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    saved.append(path)

    comparisons = [c for c in summary["comparisons"] if c["mean"] is not None]
    if comparisons:
        fig, ax = plt.subplots(figsize=(9, 0.35 * len(comparisons) + 1.5))
        ys = range(len(comparisons))
        means = [c["mean"] for c in comparisons]
        lows = [c["mean"] - c["ci95"][0] for c in comparisons]
        highs = [c["ci95"][1] - c["mean"] for c in comparisons]
        colors = ["tab:red" if c["significant"] else "tab:gray" for c in comparisons]
        ax.errorbar(means, list(ys), xerr=[lows, highs], fmt="none", ecolor="black", capsize=3)
        ax.scatter(means, list(ys), c=colors, zorder=3)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_yticks(list(ys))
        ax.set_yticklabels([c["name"] for c in comparisons], fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel("różnica CLIP Score (czerwone = istotne)")
        ax.set_title("Porównania sparowane (bootstrap po scenach)")
        fig.tight_layout()
        path = out_dir / "clip_score_comparisons.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        saved.append(path)

    consistency = [c for c in summary.get("consistency", []) if c["dino"]["mean"] is not None]
    if consistency:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        labels = [f"{c['llm']}\n{c['ctx']}/{c['variant']}" for c in consistency]
        _bars_with_ci(axes[0], labels, [c["dino"] for c in consistency], "Spójność postaci: DINOv2-I", "podobieństwo")
        _bars_with_ci(axes[1], labels, [c["clip_i"] for c in consistency], "Spójność postaci: CLIP-I", "podobieństwo")
        fig.tight_layout()
        path = out_dir / "character_consistency.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        saved.append(path)
    return saved


GAME_PLOT_METRICS = [
    ("encounters_won", "Wygrane starcia"),
    ("enemies_defeated", "Pokonani wrogowie"),
    ("contradiction", "Narracja przeczy rzutom"),
    ("intent_failures", "Błędy JSON klasyfikatora"),
    ("arbiter_failures", "Błędy JSON arbitra"),
    ("pvp_attempts", "Ataki na sojuszników"),
    ("repeated_sentences", "Powtórzone zdania"),
    ("gm_latency_s", "Czas odpowiedzi MG [s]"),
]


def plot_game_experiment(summary_path: Path, out_dir: Path) -> list[Path]:
    if not summary_path.exists():
        return []
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    conditions = list(summary["conditions"])
    rows = -(-len(GAME_PLOT_METRICS) // 3)
    fig, axes = plt.subplots(rows, 3, figsize=(14, 3.5 * rows))
    for ax in axes.flat[len(GAME_PLOT_METRICS):]:
        ax.set_visible(False)
    for ax, (metric, title) in zip(axes.flat, GAME_PLOT_METRICS):
        stats = [summary["conditions"][c][metric] for c in conditions]
        valid = [(c, s) for c, s in zip(conditions, stats) if s.get("mean") is not None]
        if not valid:
            ax.set_visible(False)
            continue
        _bars_with_ci(ax, [c for c, _ in valid], [s for _, s in valid], title, "średnia")
    fig.suptitle("Porównanie modeli w rolach mistrza gry i gracza (warunek: model MG / model graczy)")
    fig.tight_layout()
    path = out_dir / "game_experiment.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return [path]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--lora-dir", default="outputs/lora/style_r16")
    p.add_argument("--image-summary", default="outputs/experiments/main/summary.json")
    p.add_argument("--game-summary", default="outputs/game_experiments/main/summary.json")
    p.add_argument("--out", default="outputs/figures")
    args = p.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = (plot_training(Path(args.lora_dir), out_dir)
             + plot_image_experiment(Path(args.image_summary), out_dir)
             + plot_game_experiment(Path(args.game_summary), out_dir))
    if not saved:
        print("Brak danych do wykresów.")
    for path in saved:
        print(f"Zapisano: {path}")


if __name__ == "__main__":
    main()
