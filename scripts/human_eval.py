"""
Ocena ludzka obrazów: porównanie parami LoRA vs base (te same: model opisujący scenę, kontekst, scena i seed).
CLIP Score nie mierzy estetyki, więc to uzupełnienie metryk automatycznych.

Kroki:
  1. build   - losuje pary i tworzy samodzielną stronę HTML (human_eval.html) oraz klucz (human_eval_key.json).
               Kolejność obrazów A/B jest losowa, a klucz mówi, który z nich to LoRA.
  2. Otwórz human_eval.html w przeglądarce, odpowiedz na pytania i kliknij "Pobierz odpowiedzi" (human_eval_answers.json).
  3. analyze - liczy odsetek wygranych LoRA (bez remisów), przedział Wilsona 95% i dokładny test znaków.

Przykład:
  python -m scripts.human_eval build --exp outputs/experiments/main --pairs 30
  python -m scripts.human_eval analyze --key outputs/experiments/main/human_eval_key.json --answers human_eval_answers.json
"""
import argparse
import base64
import html
import io
import json
import math
import random
from pathlib import Path

CRITERIA = {
    "match": "Który obraz lepiej pasuje do opisu sceny?",
    "style": "Który obraz wygląda lepiej (estetyka, spójność stylu)?",
}


def find_pairs(exp_dir: Path) -> list[dict]:
    """Pary obrazów base/lora różniące się tylko wariantem."""
    pairs = []
    for base in sorted((exp_dir / "images").glob("*/*/base/*.png")):
        lora = base.parent.parent / "lora" / base.name
        if lora.exists():
            llm, ctx = base.parent.parent.parent.name, base.parent.parent.name
            pairs.append({"id": f"{llm}|{ctx}|{base.stem}", "base": base, "lora": lora})
    return pairs


def load_scene_texts(scenes_path: Path) -> dict[str, str]:
    if not scenes_path.exists():
        return {}
    return {s["id"]: s["text_pl"] for s in json.loads(scenes_path.read_text(encoding="utf-8"))}


def encode(path: Path, size: int) -> str:
    from PIL import Image

    image = Image.open(path).convert("RGB")
    image.thumbnail((size, size))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def build_survey(pairs: list[dict], n: int, seed: int, scene_texts: dict[str, str], size: int = 512) -> tuple[str, dict]:
    """Zwraca (HTML ankiety, klucz {pair_id: strona LoRA}). Strony A/B są losowane osobno dla każdej pary."""
    rng = random.Random(seed)
    chosen = rng.sample(pairs, min(n, len(pairs)))
    key: dict[str, str] = {}
    cards = []
    for i, pair in enumerate(chosen, 1):
        lora_side = rng.choice(["A", "B"])
        key[pair["id"]] = lora_side
        sides = {"A": pair["base"], "B": pair["lora"]} if lora_side == "B" else {"A": pair["lora"], "B": pair["base"]}
        scene_id = pair["id"].split("|")[-1].split("_s")[0]
        description = html.escape(scene_texts.get(scene_id, ""))
        questions = "".join(
            f"<fieldset><legend>{html.escape(text)}</legend>"
            + "".join(
                f"<label><input type='radio' name='{pair['id']}::{crit}' value='{value}'> {label}</label> "
                for value, label in (("A", "Obraz A"), ("B", "Obraz B"), ("=", "Remis"))
            )
            + "</fieldset>"
            for crit, text in CRITERIA.items()
        )
        cards.append(
            f"<section><h2>Para {i}/{len(chosen)}</h2><p class='desc'>{description}</p><div class='pair'>"
            f"<figure><img src='{encode(sides['A'], size)}'><figcaption>A</figcaption></figure>"
            f"<figure><img src='{encode(sides['B'], size)}'><figcaption>B</figcaption></figure></div>{questions}</section>"
        )
    page = f"""<!doctype html><html lang='pl'><head><meta charset='utf-8'><title>Ocena obrazów</title>
<style>body{{font-family:sans-serif;max-width:1100px;margin:auto;padding:1em}}section{{border-bottom:2px solid #ccc;margin:2em 0}}
.pair{{display:flex;gap:1em}}img{{width:100%}}figure{{margin:0;flex:1}}figcaption{{text-align:center;font-weight:bold}}
.desc{{font-style:italic}}fieldset{{margin:.5em 0}}button{{font-size:1.1em;padding:.6em 1.2em}}</style></head><body>
<h1>Ocena obrazów</h1><p>Dla każdej pary wybierz lepszy obraz w obu kryteriach (kolejność jest losowa i nie wiadomo, który obraz pochodzi z jakiego wariantu).</p>
{''.join(cards)}
<button onclick='save()'>Pobierz odpowiedzi</button>
<script>
function save() {{
  const answers = {{}};
  document.querySelectorAll("input[type=radio]:checked").forEach(el => {{
    const [id, crit] = el.name.split("::");
    (answers[id] = answers[id] || {{}})[crit] = el.value;
  }});
  const blob = new Blob([JSON.stringify(answers, null, 2)], {{type: "application/json"}});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "human_eval_answers.json";
  a.click();
}}
</script></body></html>"""
    return page, key


def wilson_interval(wins: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = wins / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - margin), min(1.0, center + margin))


def sign_test_p(wins: int, n: int) -> float:
    """Dwustronny dokładny test znaków przy hipotezie zerowej 50/50."""
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(0, min(wins, n - wins) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def analyze(key: dict[str, str], answers: dict[str, dict[str, str]]) -> dict:
    """Odsetek wygranych LoRA per kryterium (remisy pomijane), z przedziałem Wilsona i testem znaków."""
    result = {}
    for crit in CRITERIA:
        lora_wins = base_wins = ties = 0
        for pair_id, lora_side in key.items():
            vote = answers.get(pair_id, {}).get(crit)
            if vote is None:
                continue
            if vote == "=":
                ties += 1
            elif vote == lora_side:
                lora_wins += 1
            else:
                base_wins += 1
        decided = lora_wins + base_wins
        low, high = wilson_interval(lora_wins, decided)
        result[crit] = {
            "lora_wins": lora_wins, "base_wins": base_wins, "ties": ties,
            "lora_win_rate": lora_wins / decided if decided else None,
            "ci95": [low, high], "p_value": sign_test_p(lora_wins, decided),
        }
    return result


def render_report(result: dict) -> str:
    lines = ["| Kryterium | LoRA | base | remisy | odsetek wygranych LoRA [95% CI] | p (test znaków) |", "|---|---|---|---|---|---|"]
    for crit, r in result.items():
        rate = "brak danych" if r["lora_win_rate"] is None else \
            f"{r['lora_win_rate']:.0%} [{r['ci95'][0]:.0%}, {r['ci95'][1]:.0%}]"
        lines.append(f"| {CRITERIA[crit]} | {r['lora_wins']} | {r['base_wins']} | {r['ties']} | {rate} | {r['p_value']:.3f} |")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build")
    b.add_argument("--exp", default="outputs/experiments/main")
    b.add_argument("--pairs", type=int, default=30)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--scenes", default="data/evaluation/scenes.json")
    a = sub.add_parser("analyze")
    a.add_argument("--key", default="outputs/experiments/main/human_eval_key.json")
    a.add_argument("--answers", required=True)
    args = p.parse_args()

    if args.command == "build":
        exp = Path(args.exp)
        pairs = find_pairs(exp)
        if not pairs:
            raise SystemExit(f"Brak par base/lora w {exp / 'images'}")
        page, key = build_survey(pairs, args.pairs, args.seed, load_scene_texts(Path(args.scenes)))
        (exp / "human_eval.html").write_text(page, encoding="utf-8")
        (exp / "human_eval_key.json").write_text(json.dumps(key, indent=2), encoding="utf-8")
        print(f"Ankieta: {exp / 'human_eval.html'} ({len(key)} par); klucz: {exp / 'human_eval_key.json'}")
    else:
        key = json.loads(Path(args.key).read_text(encoding="utf-8"))
        answers = json.loads(Path(args.answers).read_text(encoding="utf-8"))
        print(render_report(analyze(key, answers)))


if __name__ == "__main__":
    main()
