import json

import pytest
from PIL import Image

from scripts import human_eval, run_game_experiments as rge
from src.orchestrator.transcript_metrics import (
    consecutive_overlap_rate,
    contradicts_outcome,
    english_word_ratio,
    invented_roll_rate,
    mechanics_contradiction_rate,
    repeated_sentence_rate,
    transcript_metrics,
)


def test_english_ratio_detects_language_slips():
    assert english_word_ratio("Arin wchodzi do ciemnej jaskini.") == 0
    assert english_word_ratio("The goblin attacks you with the sword") > 0.4


def test_repetition_metrics():
    msg = "Ciemny las otacza was z każdej strony."
    assert repeated_sentence_rate([msg, msg, "Zupełnie inne zdanie o czymś innym."]) == pytest.approx(2 / 3)
    assert repeated_sentence_rate([]) == 0
    assert consecutive_overlap_rate(["idę do lasu szukać wilków", "idę do lasu szukać wilków"]) == 1
    assert consecutive_overlap_rate(["idę do lasu", "otwieram starą skrzynię"]) == 0


def test_contradiction_detection_handles_negations():
    assert contradicts_outcome("Miecz trafia goblina i rani go głęboko.", hit=False)
    assert contradicts_outcome("Cios chybia, a goblin się śmieje.", hit=True)
    assert not contradicts_outcome("Miecz nie trafia, goblin uskakuje.", hit=False)
    assert not contradicts_outcome("Ostrze rani goblina.", hit=True)


def test_contradiction_rate_only_counts_attacks():
    log = [
        {"attacks": 1, "hits": 0, "narration": "Cios trafia wroga."},
        {"attacks": 1, "hits": 1, "narration": "Cios trafia wroga."},
        {"attacks": 0, "hits": 0, "narration": "Rozmowa."},
    ]
    assert mechanics_contradiction_rate(log) == 0.5
    assert mechanics_contradiction_rate([{"attacks": 0, "hits": 0, "narration": ""}]) is None


def test_transcript_metrics_summary():
    history = [
        {"speaker": "GM", "type": "narration", "content": "Las jest ciemny. Rzut k20: wynik 14."},
        {"speaker": "Arin", "type": "dialog", "content": "Idziemy dalej ścieżką."},
        {"speaker": "Arin", "type": "dialog", "content": "Idziemy dalej ścieżką."},
    ]
    metrics = transcript_metrics(history, [])
    assert metrics["gm_messages"] == 1 and metrics["player_messages"] == 2
    assert metrics["player_repeat_rate"] == 1 and metrics["mechanics_contradiction_rate"] is None
    assert metrics["invented_rolls_gm"] == 1 and metrics["invented_rolls_players"] == 0


def test_invented_roll_detection():
    assert invented_roll_rate(["Rzut k20 + modyfikator... Wynik: 17.", "Cicho wchodzę do jaskini.", "Wynik 12"]) == pytest.approx(2 / 3)
    assert invented_roll_rate([]) == 0


def make_runs(values):
    return {seed: {"seed": seed, "completed": 1.0, "contradiction": v} for seed, v in enumerate(values)}


def test_game_experiment_summary_pairs_by_seed_and_marks_improvement():
    results = {"base/base": make_runs([0.5, 0.6, 0.5, 0.6]), "better/base": make_runs([0.1, 0.2, 0.1, 0.2])}
    summary = rge.summarize_results(results, ["base/base", "better/base"])
    comparison = next(c for c in summary["comparisons"] if c["metric"] == "contradiction")
    assert comparison["mean"] < 0 and comparison["significant"] and comparison["n_pairs"] == 4
    markdown = rge.render_markdown(summary, ["base/base", "better/base"])
    assert "narracja przeczy rzutom" in markdown and "| tak |" in markdown
    assert rge.split_condition("qwen2.5:7b/llama3") == ("qwen2.5:7b", "llama3")


def test_progress_metrics_come_from_mechanics_of_saved_games():
    def run(seed, won):
        return {"seed": seed, "completed": 1.0, "outcome": "limit",
                "mechanics": {"encounters_started": 2, "encounters_won": won, "enemies_defeated": won + 1}}

    results = {"base/base": {s: run(s, 0) for s in range(4)}, "better/base": {s: run(s, 1) for s in range(4)}}
    summary = rge.summarize_results(results, ["base/base", "better/base"])
    assert summary["conditions"]["base/base"]["encounters_started"]["mean"] == 2
    assert summary["conditions"]["better/base"]["enemies_defeated"]["mean"] == 2
    won = next(c for c in summary["comparisons"] if c["metric"] == "encounters_won")
    assert won["mean"] == 1 and won["significant"]
    assert "wygrane starcia" in rge.render_markdown(summary, ["base/base", "better/base"])
    assert rge.metric_value({"mechanics": {"encounters_won": 1}}, "contradiction") is None


def test_human_eval_roundtrip(tmp_path):
    exp = tmp_path / "exp"
    for variant, color in (("base", "red"), ("lora", "blue")):
        folder = exp / "images" / "llama3" / "ctx" / variant
        folder.mkdir(parents=True)
        for scene in ("s01_s42", "s02_s42"):
            Image.new("RGB", (16, 16), color).save(folder / f"{scene}.png")
    pairs = human_eval.find_pairs(exp)
    assert len(pairs) == 2

    page, key = human_eval.build_survey(pairs, 2, seed=1, scene_texts={"s01": "Opis <sceny>"}, size=16)
    assert "Opis &lt;sceny&gt;" in page and "llama3|ctx|s01_s42" in key
    assert page.count("data:image/jpeg;base64,") == 4

    # Respondent zawsze wybiera LoRA: wygrane LoRA muszą być pełne niezależnie od losowej kolejności A/B.
    answers = {pid: {"match": side, "style": side} for pid, side in key.items()}
    result = human_eval.analyze(key, answers)
    assert result["match"]["lora_wins"] == 2 and result["match"]["lora_win_rate"] == 1.0
    assert result["style"]["base_wins"] == 0


def test_statistics_helpers():
    assert human_eval.sign_test_p(5, 5) == pytest.approx(0.0625)
    assert human_eval.sign_test_p(0, 0) == 1.0
    low, high = human_eval.wilson_interval(15, 30)
    assert low < 0.5 < high


def test_plot_scripts_render_figures(tmp_path):
    pytest.importorskip("matplotlib")
    from scripts import plot_results

    log = tmp_path / "lora"
    log.mkdir()
    (log / "train_log.csv").write_text("step,loss,lr,grad_norm\n1,0.2,0,0\n2,0.1,0,0\n", encoding="utf-8")
    (log / "eval_log.csv").write_text("step,val_loss,clip_score\n0,0.13,32.0\n2,0.12,33.0\n", encoding="utf-8")
    assert [p.name for p in plot_results.plot_training(log, tmp_path)] == ["lora_training.png"]

    stats = {"n": 3, "mean": 0.2, "std": 0.1, "ci95": [0.1, 0.3]}
    summary = {"conditions": {"a/b": {m: stats for m, _ in plot_results.GAME_PLOT_METRICS}}}
    summary_path = tmp_path / "summary.json"
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    assert [p.name for p in plot_results.plot_game_experiment(summary_path, tmp_path)] == ["game_experiment.png"]
