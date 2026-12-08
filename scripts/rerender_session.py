"""
Ponowne wygenerowanie ilustracji zapisanej sesji obecnym torem (reżyser sceny -> prompt -> warianty -> CLIP)
i porównanie z obrazami z gry: te same narracje, ten sam stan gry (HP, wrogowie) i ten sam seed pierwszego
wariantu. Wynik: <sesja>/rerender/compare.html (stary obraz | nowy obraz | wszystkie warianty z ocenami).

Użycie:
    python -m scripts.rerender_session outputs/sessions/20261206_141604_las_szeptow [--candidates 3]
"""
import argparse
import html
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dotenv import load_dotenv  # noqa: E402

from src.game_state.party import PLAYER_PRESETS  # noqa: E402
from src.game_state.scenario import load_scenario  # noqa: E402
from src.image_gen import ImageGenConfig, IllustrationPipeline  # noqa: E402

load_dotenv()

HISTORY_TYPES = {"narration", "dialog", "action"}
# Nazwa wroga w dzienniku ("Goblin 1", "Troll Leśny") -> klucz szablonu.
ENEMY_PREFIXES = {"goblin": "goblin", "wilk": "wilk", "szkielet": "szkielet", "widmo": "widmo",
                  "troll": "troll", "bandyta": "bandyta", "strażnik": "strażnik"}
PERSONAS = {p["persona"]["name"]: p["persona"] for p in PLAYER_PRESETS}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def find_narration(events: list[dict], record: dict) -> dict:
    if record.get("event_id") is not None:
        return next(e for e in events if e["id"] == record["event_id"])
    source = record.get("scene", {}).get("source_text", "").removeprefix("GM: ")[:80]
    return next(e for e in events if e["type"] == "narration" and e["turn"] == record["turn"]
                and e["text"].startswith(source))


def state_before(events: list[dict], event_id: int) -> SimpleNamespace:
    """
    Stan gry z ostatniego zdarzenia "status" przed narracją. Narracja o pojawieniu się wrogów powstaje już po
    ich dodaniu do gry, a status z nimi zapisywany jest dopiero później - wtedy wrogowie są z następnego statusu.
    """
    statuses = [e for e in events if e["type"] == "status"]
    before = [e for e in statuses if e["id"] < event_id]
    after = [e for e in statuses if e["id"] > event_id]
    status = before[-1] if before else statuses[0]   # wstęp jest przed pierwszym statusem
    enemies = status.get("enemies", []) or (after[0].get("enemies", []) if after and before else [])
    players = [SimpleNamespace(name=p["name"], hp=p["hp"], max_hp=p["max_hp"], inventory=p["inventory"],
                               persona=PERSONAS.get(p["name"], {})) for p in status["players"]]
    npcs = []
    for enemy in enemies:
        prefix = enemy["name"].split()[0].lower()
        kind = ENEMY_PREFIXES.get(prefix, prefix)
        npcs.append(SimpleNamespace(name=enemy["name"], kind=kind, hostile=True, active=enemy["hp"] > 0))
    return SimpleNamespace(players=players, active_npcs=npcs)


def history_until(events: list[dict], event_id: int) -> list[str]:
    lines = [f"{e['speaker']}: {e['text']}" for e in events if e["type"] in HISTORY_TYPES and e["id"] <= event_id]
    return lines[-4:]


def make_llm():
    from llama_index.llms.ollama import Ollama

    return Ollama(model=os.getenv("OLLAMA_MODEL", "qwen2.5:7b"),
                  base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"), request_timeout=300.0,
                  context_window=int(os.getenv("OLLAMA_CONTEXT_WINDOW", "8192")),
                  additional_kwargs={"num_predict": int(os.getenv("OLLAMA_MAX_TOKENS", "800"))})


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser()
    parser.add_argument("session", help="Folder sesji (outputs/sessions/...)")
    parser.add_argument("--candidates", type=int, default=3)
    parser.add_argument("--scenario", default="las_szeptow")
    parser.add_argument("--out", default="rerender", help="Podfolder sesji na wynik")
    parser.add_argument("--layout", default=None, help="gligen / none (domyślnie IMAGE_LAYOUT)")
    parser.add_argument("--picker", default=None, help="detector / clip (domyślnie IMAGE_PICKER)")
    parser.add_argument("--baseline", default=None, help="Podfolder innego przebiegu do pokazania obok")
    parser.add_argument("--turns", default="", help="Tylko te tury, np. 20,23,26")
    parser.add_argument("--inpaint-kinds", default=None, help="Wrogowie przemalowywani osobno, np. szkielet,goblin")
    parser.add_argument("--inpaint-model", default=None, help="Model inpaintingu; pusty napis = UNet SD 1.5")
    args = parser.parse_args()

    session = Path(args.session)
    events = read_jsonl(session / "events.jsonl")
    old_records = read_jsonl(session / "images" / "index.jsonl")
    if args.turns:
        wanted = {int(t) for t in args.turns.split(",")}
        old_records = [r for r in old_records if r["turn"] in wanted]
    out = session / args.out
    if (out / "images" / "index.jsonl").exists():
        (out / "images" / "index.jsonl").unlink()
    (out / "candidates").mkdir(parents=True, exist_ok=True)

    config = ImageGenConfig(mode="deferred", output_dir=str(out / "images"), candidates=args.candidates,
                            max_images=len(old_records) + 1, planned_turns=0, lora_paths=[],
                            max_candidates=max(args.candidates, ImageGenConfig().max_candidates),
                            base_seed=old_records[0]["seed"] if old_records else 42)
    if args.layout:
        config.layout = args.layout
    if args.picker:
        config.picker = args.picker
    if args.inpaint_kinds is not None:
        config.inpaint_kinds = [k.strip() for k in args.inpaint_kinds.split(",") if k.strip()]
    if args.inpaint_model is not None:
        config.inpaint_model_id = args.inpaint_model
    pipeline = IllustrationPipeline(make_llm(), config, setting=load_scenario(args.scenario).visual)

    original_generate = pipeline.generator.generate

    def keep_candidates(prompt, negative_prompt="", seed=None, **kw):
        image = original_generate(prompt, negative_prompt, seed=seed, **kw)
        image.save(out / "candidates" / f"seed_{seed}.png")
        return image

    pipeline.generator.generate = keep_candidates

    plans = []
    for record in old_records:
        narration = find_narration(events, record)
        state = state_before(events, narration["id"])
        message = {"type": "narration", "turn": record["turn"], "event_id": narration["id"]}
        job = pipeline.plan_scene(message, state, history_until(events, narration["id"]))
        job.seed = record["seed"]   # pierwszy wariant z tym samym seedem co obraz z gry
        pipeline.queue.append(job)
        plans.append((record, job))
        print(f"tura {record['turn']:>2}: ważność {job.scene.importance} | {job.prompt[:150]}")

    pipeline.close()
    new_records = read_jsonl(out / "images" / "index.jsonl")
    write_compare(out, plans, new_records, config.importance_threshold, args.baseline)
    print(f"Porównanie: {(out / 'compare.html').resolve()}")


def write_compare(out: Path, plans, new_records: list[dict], threshold: int, baseline: str | None = None) -> None:
    rows = []
    for (old, job), new in zip(plans, new_records):
        selection = new.get("selection", {})
        cands = []
        for i, seed in enumerate(selection.get("seeds", [new["seed"]])):
            score = selection.get("scores", [{}] * 3)[i] if selection.get("scores") else {}
            mark = " chosen" if i == selection.get("chosen", 0) else ""
            cands.append(f"<figure class='c{mark}'><img src='candidates/seed_{seed}.png'>"
                         f"<figcaption>seed {seed}<br>{html.escape(json.dumps(score))}</figcaption></figure>")
        skipped = (" <b class='skip'>(w grze pominięta: ważność "
                   f"{job.scene.importance} &lt; {threshold})</b>" if job.scene.importance < threshold else "")
        middle = (f"<figure><img src='../{baseline}/images/{html.escape(new['image_file'])}'>"
                  f"<figcaption>{html.escape(baseline)}</figcaption></figure>" if baseline else "")
        rows.append(f"""
<section>
  <h2>Tura {old['turn']}{skipped}</h2>
  <p class='src'>{html.escape(job.scene.source_text[:500])}</p>
  <div class='pair'>
    <figure><img src='../images/{html.escape(old['image_file'])}'><figcaption>przed</figcaption></figure>
    {middle}
    <figure><img src='images/{html.escape(new['image_file'])}'><figcaption>po ({out.name})</figcaption></figure>
  </div>
  <p><b>Prompt przed:</b> {html.escape(old['prompt'])}</p>
  <p><b>Prompt po:</b> {html.escape(new['prompt'])}</p>
  <div class='cands'>{''.join(cands)}</div>
</section>""")
    page = f"""<!DOCTYPE html><html lang='pl'><head><meta charset='utf-8'><title>Porównanie ilustracji</title>
<style>body{{font-family:Segoe UI,sans-serif;max-width:1100px;margin:auto;background:#1b1b1f;color:#ddd}}
section{{border-bottom:1px solid #444;padding:12px 0}} .pair img{{width:340px}} .pair,.cands{{display:flex;gap:10px}}
.cands img{{width:200px}} figure{{margin:0}} figcaption{{font-size:11px;color:#aaa;max-width:200px;word-break:break-all}}
.c.chosen img{{outline:3px solid #4caf50}} .src{{color:#bbb;font-style:italic}} .skip{{color:#e0a030}}</style>
</head><body><h1>Ilustracje: przed i po poprawkach</h1>{''.join(rows)}</body></html>"""
    (out / "compare.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    main()
