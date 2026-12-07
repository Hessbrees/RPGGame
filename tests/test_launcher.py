import json
import subprocess
import sys

import pytest

from src import launcher
from src.game_state.party import PLAYER_PRESETS
from src.launcher import LaunchSettings, build_args, validate


def test_defaults_map_to_minimal_command_line():
    args = build_args(LaunchSettings(), base_model="llama3")
    assert args == ["--scenario", "las_szeptow", "--vibe", "zrównoważona", "--turns", "10", "--players", "2"]


def test_every_option_is_passed_to_main():
    settings = LaunchSettings(scenario="ruiny_elderath", vibe="trudna", turns=6, players=2, gm_model="qwen2.5:7b",
                              player_models=["llama3", "mistral"], illustrate="off", seed=" 7 ",
                              open_report=False, pdf=False, keep_journal=True, plain=True)
    args = build_args(settings, base_model="llama3")
    assert args[args.index("--gm-model") + 1] == "qwen2.5:7b"
    assert args[args.index("--player-model") + 1:args.index("--player-model") + 3] == ["llama3", "mistral"]
    assert args[args.index("--seed") + 1] == "7"
    for flag in ("--no-open", "--no-pdf", "--keep-journal", "--plain"):
        assert flag in args
    assert args[args.index("--illustrate") + 1] == "off"


def test_player_models_follow_player_count_and_default_model_is_omitted():
    one = LaunchSettings(players=1, player_models=["mistral", "qwen2.5:7b"])
    assert build_args(one, base_model="llama3")[-2:] == ["--player-model", "mistral"]
    same = LaunchSettings(gm_model="llama3", player_models=["llama3", ""])
    assert "--player-model" not in build_args(same, base_model="llama3")
    assert "--gm-model" not in build_args(same, base_model="llama3")


def test_args_are_accepted_by_main_parser(monkeypatch):
    import main
    settings = LaunchSettings(turns=3, seed="5", illustrate="deferred", gm_model="mistral", player_models=["qwen2.5:7b"])
    monkeypatch.setattr(sys, "argv", ["main.py", *build_args(settings, base_model="llama3")])
    parsed = main.parse_args()
    assert (parsed.turns, parsed.seed, parsed.illustrate, parsed.gm_model) == (3, 5, "deferred", "mistral")
    assert parsed.player_model == ["qwen2.5:7b", "llama3"]


def test_validation_rejects_bad_seed_and_turns():
    assert validate(LaunchSettings(seed="abc"))
    assert validate(LaunchSettings(turns=0))
    assert not validate(LaunchSettings(seed="-3"))


def test_settings_round_trip_and_bad_values_are_fixed(tmp_path):
    path = tmp_path / "settings.json"
    LaunchSettings(turns=4, vibe="spokojna", seed="9").save(path)
    assert LaunchSettings.load(path).turns == 4 and LaunchSettings.load(path).seed == "9"
    path.write_text(json.dumps({"scenario": "nie_ma", "vibe": "?", "turns": 999, "players": 7, "unknown": 1}),
                    encoding="utf-8")
    fixed = LaunchSettings.load(path)
    assert (fixed.scenario, fixed.vibe, fixed.turns, fixed.players) == ("las_szeptow", "zrównoważona", 50,
                                                                         len(PLAYER_PRESETS))
    assert LaunchSettings.load(tmp_path / "missing.json") == LaunchSettings()


def test_game_starts_in_its_own_console_and_waits_before_closing(monkeypatch):
    calls = {}

    def fake_popen(cmd, **kwargs):
        calls.update(cmd=cmd, **kwargs)
        return "process"

    monkeypatch.setattr(launcher.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(launcher.sys, "executable", r"C:\venv\Scripts\pythonw.exe")
    monkeypatch.setattr(launcher.Path, "exists", lambda self: True)
    assert launcher.start_game(LaunchSettings(turns=2)) == "process"
    assert calls["cmd"][0].endswith("python.exe") and calls["cmd"][1].endswith("main.py")
    assert calls["env"]["RPGGAME_PAUSE"] == "1"
    if sys.platform == "win32":
        assert calls["creationflags"] == subprocess.CREATE_NEW_CONSOLE


def test_ollama_model_list_skips_embeddings_and_handles_offline(monkeypatch):
    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self, *args):
            return json.dumps({"models": [{"name": "llama3:latest"}, {"name": "nomic-embed-text:latest"},
                                          {"name": "qwen2.5:7b"}]}).encode()

    monkeypatch.setattr(launcher.urllib.request, "urlopen", lambda url, timeout: Response())
    assert launcher.fetch_models("http://x") == ["llama3", "qwen2.5:7b"]

    def offline(url, timeout):
        raise OSError("connection refused")

    monkeypatch.setattr(launcher.urllib.request, "urlopen", offline)
    assert launcher.fetch_models("http://x") is None


def test_window_builds_without_errors(monkeypatch, tmp_path):
    tk = pytest.importorskip("tkinter")
    try:
        probe = tk.Tk()
        probe.destroy()
    except tk.TclError:
        pytest.skip("brak ekranu dla tkinter")
    monkeypatch.setattr(launcher, "SETTINGS_FILE", tmp_path / "s.json")
    monkeypatch.setattr(launcher, "fetch_models", lambda: None)
    monkeypatch.setattr(tk.Tk, "mainloop", lambda self: self.destroy())
    launcher.run()
