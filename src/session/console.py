import re
import sys
from contextlib import contextmanager, nullcontext

try:
    from rich import box
    from rich.console import Console, Group
    from rich.panel import Panel
    from rich.rule import Rule
    from rich.table import Table
    from rich.text import Text
except ImportError:  # rich jest opcjonalny - bez niego zostaje zwykły tekst
    Console = None

GM_STYLE = "gold3"
SYSTEM_STYLE = "magenta"
PLAYER_STYLES = ["green3", "deep_sky_blue1", "orchid", "dark_orange"]
DECLARED_ACTION = re.compile(
    r"(?:^|(?<=[\s.!?\"'„”]))[*_]*AKCJA[\s*_]*:[\s*_]*(.+?)[\s*_]*$", re.IGNORECASE | re.MULTILINE
)
PHASE_TITLES = {"free": "Rozmowa swobodna", "combat": "Starcie (tryb turowy)"}


def split_declared_action(text: str) -> tuple[str, str]:
    """Oddziela linię 'AKCJA: ...' od opisu gracza. Zwraca (opis, deklaracja)."""
    match = DECLARED_ACTION.search(text)
    if not match:
        return text.strip(), ""
    body = (text[: match.start()] + text[match.end():]).strip()
    return body, match.group(1).strip()


def hp_bar(hp: int, max_hp: int, width: int = 12) -> tuple[str, str]:
    """Pasek HP z kolorem: zielony > 60%, żółty > 30%, czerwony poniżej."""
    ratio = max(0.0, min(1.0, hp / max_hp)) if max_hp else 0.0
    filled = round(ratio * width)
    color = "green" if ratio > 0.6 else "yellow" if ratio > 0.3 else "red"
    return "█" * filled + "░" * (width - filled), color


class GameConsole:
    """
    Wyświetla zdarzenia sesji w terminalu. W prawdziwym terminalu używa biblioteki rich (kolorowe panele
    dla każdej postaci, paski HP, wyróżnione rzuty); przy przekierowaniu do pliku (np. transkrypty
    eksperymentów) wypisuje zwykły tekst w dotychczasowym formacie.
    """

    def __init__(self, fancy: bool | None = None):
        self._fancy = fancy
        self._console = None
        self._player_styles: dict[str, str] = {}

    @property
    def fancy(self) -> bool:
        if Console is None:
            return False
        if self._fancy is not None:
            return self._fancy
        return bool(getattr(sys.stdout, "isatty", lambda: False)())

    @property
    def rich(self):
        if self._console is None:
            self._console = Console(highlight=False)
        return self._console

    def style_for(self, speaker: str | None) -> str:
        if speaker in (None, "", "System"):
            return SYSTEM_STYLE
        if speaker == "GM":
            return GM_STYLE
        if speaker not in self._player_styles:
            self._player_styles[speaker] = PLAYER_STYLES[len(self._player_styles) % len(PLAYER_STYLES)]
        return self._player_styles[speaker]

    @contextmanager
    def waiting(self, label: str):
        """Animowany wskaźnik w czasie oczekiwania na model (tylko w terminalu)."""
        ctx = self.rich.status(f"[dim]{label}[/]", spinner="dots") if self.fancy else nullcontext()
        with ctx:
            yield

    def show(self, event: dict) -> None:
        if self.fancy:
            self._show_rich(event)
        else:
            self._show_plain(event)

    # ------------------------------------------------------------------
    # Zwykły tekst (transkrypty)
    # ------------------------------------------------------------------
    def _show_plain(self, e: dict) -> None:
        kind, text, speaker = e["type"], e.get("text", ""), e.get("speaker")
        if kind == "header":
            print("\n" + "=" * 60)
            print(f"Scenariusz: {e.get('scenario', '')} | styl: {e.get('vibe', '')}")
        elif kind == "phase":
            print(f"\n--- {PHASE_TITLES.get(e.get('phase'), text).upper()} ---\n")
        elif kind == "narration":
            print(f"GM: {text}\n")
        elif kind == "dialog":
            print(f"{speaker}: {text}\n")
        elif kind == "action":
            print(f"\n{speaker}: {text}")
        elif kind == "mechanics":
            print("[Mechanika] " + "\n[Mechanika] ".join(e.get("lines", [])))
        elif kind == "state_change":
            print(f"[Stan] {speaker}: {', '.join(e.get('changes', []))}")
        elif kind == "system":
            print(f"\n[{text}]\n")
        elif kind == "status":
            print("\n--- STAN GRY ---")
            for p in e.get("players", []):
                print(f"{'✅' if p['active'] else '❌'} {p['name']}: HP {p['hp']}/{p['max_hp']}, "
                      f"Ekwipunek: {len(p['inventory'])} przedmiotów")
            for en in e.get("enemies", []):
                print(f"👹 {en['name']}: HP {en['hp']}/{en['max_hp']}")
            print(f"Tura: {e.get('turn')}\nTrudność: {e.get('difficulty')}\nTryb: {e.get('mode')}")
            print("-----------------\n")
        elif kind == "ending":
            print("\n" + "=" * 60)
            print("Koniec gry!")
            print(text)
            print("=" * 60)
        else:
            print(text)

    # ------------------------------------------------------------------
    # rich
    # ------------------------------------------------------------------
    def _show_rich(self, e: dict) -> None:
        c = self.rich
        kind, text, speaker = e["type"], e.get("text", ""), e.get("speaker")
        if kind == "header":
            players = ", ".join(f"[{self.style_for(p['name'])}]{p['name']}[/] ({p.get('class', '')})"
                                for p in e.get("players", []))
            body = (f"[bold]{e.get('scenario', '')}[/]  ·  styl: {e.get('vibe', '')}\n"
                    f"Drużyna: {players}")
            if e.get("report"):
                body += f"\n[dim]Raport na żywo:[/] [link={e['report_uri']}]{e['report']}[/link]"
            c.print(Panel(body, title="[bold]RPGGame[/]", border_style=GM_STYLE, box=box.DOUBLE, padding=(0, 1)))
        elif kind == "phase":
            title = PHASE_TITLES.get(e.get("phase"), text)
            c.print()
            c.print(Rule(f"[bold]Tura {e.get('turn', 0)}[/] · {title}", style="grey50"))
        elif kind == "narration":
            c.print(Panel(text.strip(), title=f"[bold {GM_STYLE}]Mistrz Gry[/]", title_align="left",
                          border_style=GM_STYLE, box=box.ROUNDED, padding=(0, 1)))
        elif kind in ("dialog", "action"):
            style = self.style_for(speaker)
            if "speech" in e:  # rozmowa swobodna: mówi / robi / pyta MG
                parts = [Text(f"„{e['speech']}”", style="italic")] if e.get("speech") else []
                if e.get("deed"):
                    parts.append(Text.assemble(("➜ robi: ", f"bold {style}"), (e["deed"], "")))
                if e.get("question"):
                    parts.append(Text.assemble(("? pyta MG: ", f"bold {GM_STYLE}"), (e["question"], "")))
                parts = parts or [Text("(milczy)", style="dim")]
            else:
                body, declared = split_declared_action(text)
                parts = [Text(body)]
                if declared:
                    parts.append(Text.assemble(("➜ ", f"bold {style}"), (declared, "bold")))
            label = ("przy stole" if e.get("ooc") else "odruchowo" if e.get("reaction") else
                     "dobija" if e.get("finisher") else "mówi" if kind == "dialog" else "działa")
            if e.get("ooc"):
                parts = [Text(e.get("speech") or text, style="dim italic")]
            c.print(Panel(Group(*parts), title=f"[bold {style}]{speaker}[/] [dim]{label}[/]", title_align="left",
                          border_style=style, box=box.ROUNDED, padding=(0, 1)))
        elif kind == "mechanics":
            for line in e.get("lines", []):
                c.print(self._mechanics_line(line))
        elif kind == "state_change":
            c.print(Text(f"   ↳ {speaker}: {', '.join(e.get('changes', []))}", style="yellow"))
        elif kind == "system":
            c.print(Text(f"◆ {text}", style=f"bold {SYSTEM_STYLE}"))
        elif kind == "status":
            c.print(self._status_table(e))
        elif kind == "ending":
            c.print()
            c.print(Panel(f"[bold]{text}[/]", title="Koniec gry", border_style=GM_STYLE, box=box.DOUBLE))
        else:
            c.print(text)

    @staticmethod
    def _mechanics_line(line: str):
        t = Text("   🎲 " + line, style="grey62")
        t.highlight_regex(r"k20=\S+", "cyan")
        t.highlight_regex(r"\b(trafienie|sukces|udana|krytyczne)\b", "bold green")
        t.highlight_regex(r"\b(pudło|porażka|nieudana)\b", "red")
        t.highlight_regex(r"\d+ obrażeń", "bold red")
        t.highlight_regex(r"\b(pada|nieprzytomn\w*|odrzuca)\b", "bold magenta")
        return t

    def _status_table(self, e: dict):
        table = Table(box=box.SIMPLE_HEAD, show_edge=False, pad_edge=False, header_style="dim",
                      caption=f"tura {e.get('turn')} · trudność {e.get('difficulty')} · tryb {e.get('mode')}",
                      caption_style="dim", caption_justify="left")
        table.add_column("Postać")
        table.add_column("HP")
        table.add_column("")
        table.add_column("Ekwipunek", overflow="fold")
        for p in e.get("players", []):
            bar, color = hp_bar(p["hp"], p["max_hp"])
            name = Text(p["name"], style=f"bold {self.style_for(p['name'])}")
            state = "" if p["active"] else "[red]nieprzytomny[/]"
            table.add_row(name, Text(bar, style=color), f"{p['hp']}/{p['max_hp']} {state}",
                          ", ".join(p["inventory"]) or "-")
        for en in e.get("enemies", []):
            bar, color = hp_bar(en["hp"], en["max_hp"])
            table.add_row(Text(en["name"], style="bold red"), Text(bar, style=color), f"{en['hp']}/{en['max_hp']}", "")
        return table
