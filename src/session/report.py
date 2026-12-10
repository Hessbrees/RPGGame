"""Raport sesji w HTML: czytelna kronika rozgrywki (rozmowa, rzuty, stan drużyny, ilustracje)."""

import html
import re
from collections import Counter
from datetime import datetime

from .console import split_declared_action
from .items import item_uses, parse_line, summarize

OUTCOME_LABELS = {
    "victory": "Zwycięstwo",
    "partial": "Połowiczny sukces",
    "defeat": "Porażka",
    "limit": "Limit tur",
    "running": "Sesja w toku",
    "interrupted": "Przerwana",
}
PHASE_TITLES = {"free": "Rozmowa swobodna", "combat": "Starcie"}
REFRESH_SECONDS = 20

CSS = """
:root{--bg:#f6f1e7;--paper:#fffdf8;--ink:#2b2620;--muted:#7a6f62;--line:#e4dccd;--gm:#a86b00;--gm-bg:#fbf3e2;
--sys:#8a3ea8;--hit:#2f7d32;--miss:#a33;--heal:#1f6fa8;--chip:#efe8da;--p0:#2f8a5b;--p1:#2a6fc0;--p2:#9a46b8;--p3:#c26a12;
--shadow:0 1px 2px rgba(60,40,10,.08),0 4px 14px rgba(60,40,10,.06)}
@media (prefers-color-scheme:dark){:root{--bg:#16130f;--paper:#201c17;--ink:#ece4d6;--muted:#a59a8a;--line:#3a332a;
--gm:#e0a73a;--gm-bg:#2a2216;--sys:#c98be0;--hit:#6cc070;--miss:#e07a7a;--heal:#6fb3e8;--chip:#2c2620;
--p0:#5cc48f;--p1:#6aa6ef;--p2:#c98be0;--p3:#e9a15a;--shadow:none}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.6 system-ui,-apple-system,"Segoe UI",sans-serif}
.wrap{max-width:880px;margin:0 auto;padding:28px 20px 80px}
a{color:inherit}
.hero{margin-bottom:22px}
.eyebrow{font-size:12px;letter-spacing:.12em;text-transform:uppercase;color:var(--muted)}
h1{font:600 34px/1.2 Georgia,"Times New Roman",serif;margin:6px 0 8px}
.meta{color:var(--muted);font-size:14px;display:flex;flex-wrap:wrap;gap:6px 16px}
.badge{display:inline-block;padding:3px 10px;border-radius:999px;font-size:13px;font-weight:600;background:var(--chip)}
.badge.victory{background:#d9f0da;color:#1d5e22}.badge.partial{background:#f3ead0;color:#6b5512}
.msg.ooc .bubble{background:transparent;box-shadow:none;border:1px dashed var(--line);font-style:italic;color:var(--muted)}.badge.defeat{background:#f6d8d8;color:#7d1f1f}
.badge.running{background:#fff0c7;color:#7a5600}
@media (prefers-color-scheme:dark){.badge.victory{background:#1f3a22;color:#9fdca4}.badge.partial{background:#3a3218;color:#e8d08a}.badge.defeat{background:#3d1f1f;color:#f0a8a8}
.badge.running{background:#3a2f12;color:#f0cf7a}}
.live{margin:14px 0;padding:10px 14px;border-radius:10px;background:var(--gm-bg);border:1px solid var(--line);font-size:14px}
.party{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:12px;margin:18px 0 8px}
.card{background:var(--paper);border:1px solid var(--line);border-radius:12px;padding:12px 14px;box-shadow:var(--shadow)}
.card h3{margin:0;font-size:16px}.card .sub{color:var(--muted);font-size:13px}
.bar{height:8px;border-radius:99px;background:var(--chip);overflow:hidden;margin:8px 0 4px}
.bar>i{display:block;height:100%;border-radius:99px}
.hpnum{font-size:13px;color:var(--muted)}
.items{display:flex;flex-wrap:wrap;gap:4px;margin-top:8px}
.item{font-size:12px;padding:1px 8px;border-radius:99px;background:var(--chip)}
.item img{width:18px;height:18px;border-radius:4px;vertical-align:-4px;margin:0 4px 0 -4px}
.roll img.ico{width:22px;height:22px;border-radius:5px;vertical-align:-6px;margin-right:4px}
.gear{margin:22px 0}.gear h2{font-size:15px;margin:0 0 10px}
.gear .grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(190px,1fr));gap:10px}
.gear .it{display:flex;gap:10px;align-items:center;padding:8px;border-radius:12px;background:var(--chip)}
.gear .it img,.gear .it .noimg{width:56px;height:56px;border-radius:10px;flex:none;object-fit:cover}
.gear .it .noimg{display:grid;place-items:center;font-size:26px;background:var(--line)}
.gear .it b{display:block;font-size:14px}.gear .it span{font-size:12px;color:var(--muted)}
.toolbar{position:sticky;top:0;z-index:5;background:var(--bg);padding:10px 0;border-bottom:1px solid var(--line);
display:flex;flex-wrap:wrap;align-items:center;gap:8px 14px;font-size:13px;margin-bottom:8px}
.toolbar label{cursor:pointer;user-select:none}
.turns{display:flex;flex-wrap:wrap;gap:4px}
.turns a{text-decoration:none;padding:2px 9px;border-radius:99px;background:var(--chip);font-variant-numeric:tabular-nums}
.turns a:hover{background:var(--line)}
section.turn{scroll-margin-top:60px}
h2.turn{font:600 13px/1 system-ui,sans-serif;letter-spacing:.1em;text-transform:uppercase;color:var(--muted);
display:flex;align-items:center;gap:10px;margin:30px 0 12px}
h2.turn:after{content:"";flex:1;height:1px;background:var(--line)}
.phase{display:inline-block;font-size:12px;font-weight:600;padding:2px 10px;border-radius:99px;margin:6px 0 10px;
background:var(--chip);color:var(--muted)}
.phase.combat{background:#f6d8d8;color:#7d1f1f}
@media (prefers-color-scheme:dark){.phase.combat{background:#3d1f1f;color:#f0a8a8}}
.msg{display:grid;grid-template-columns:38px 1fr;gap:10px;margin:12px 0}
.av{width:38px;height:38px;border-radius:50%;display:grid;place-items:center;color:#fff;font-weight:700;font-size:14px}
.bubble{background:var(--paper);border:1px solid var(--line);border-radius:4px 14px 14px 14px;padding:10px 14px;box-shadow:var(--shadow)}
.who{font-size:13px;margin-bottom:2px}.who b{font-size:14px}.who span{color:var(--muted)}
.bubble p{margin:0 0 8px}.bubble p:last-child{margin:0}
.msg.gm .bubble{background:var(--gm-bg);border-color:color-mix(in srgb,var(--gm) 30%,var(--line));
font-family:Georgia,"Times New Roman",serif;font-size:16px;line-height:1.65}
.decl{margin-top:8px;font-size:13px;padding:5px 10px;border-radius:8px;background:var(--chip);font-family:system-ui,sans-serif}
.decl b{color:var(--muted);font-weight:600;margin-right:4px}
.decl.ask{border-left:3px solid var(--gm)}
.mech{margin:6px 0 6px 48px;display:flex;flex-direction:column;gap:4px}
.roll{font-size:13px;padding:4px 10px;border-radius:8px;background:var(--chip);border-left:3px solid var(--muted);
font-variant-numeric:tabular-nums}
.roll.hit{border-color:var(--hit)}.roll.miss{border-color:var(--miss);opacity:.85}.roll.heal{border-color:var(--heal)}
.roll.success{border-color:var(--hit)}
.roll .dice{font-family:ui-monospace,Consolas,monospace;font-size:12px;color:var(--muted)}
.dmg{color:var(--miss);font-weight:700}
.state{margin:2px 0 6px 48px;font-size:13px;color:var(--gm)}
.system{margin:14px 0;text-align:center;font-size:14px;font-weight:600;color:var(--sys)}
.status{margin:0 0 6px;display:flex;flex-wrap:wrap;gap:6px}
.pill{font-size:12px;padding:2px 9px;border-radius:99px;background:var(--chip);font-variant-numeric:tabular-nums}
.pill.enemy{color:var(--miss)}.pill.down{text-decoration:line-through;opacity:.7}
figure.illus{margin:10px 0 16px 48px}
figure.illus img{width:100%;max-width:768px;border-radius:12px;display:block;cursor:zoom-in;box-shadow:var(--shadow)}
figure.illus figcaption{font-size:12px;color:var(--muted);margin-top:4px}
figure.illus details{margin-top:2px}
.ending{margin:34px 0 10px;padding:18px 20px;border-radius:14px;background:var(--gm-bg);border:1px solid var(--line);
font:600 18px/1.5 Georgia,serif;text-align:center}
.stats{margin-top:20px;color:var(--muted);font-size:13px;text-align:center}
body.hide-mech .mech,body.hide-mech .state{display:none}
body.hide-status .status{display:none}
#lightbox{position:fixed;inset:0;z-index:20;background:rgba(0,0,0,.9);display:none;place-items:center;cursor:zoom-out}
#lightbox.on{display:grid}#lightbox img{max-width:96vw;max-height:94vh;border-radius:8px}
.sessions{display:grid;gap:12px;margin-top:18px}
.sessions a.card{display:grid;grid-template-columns:1fr auto;gap:4px 14px;text-decoration:none}
.sessions a.card:hover{border-color:var(--gm)}
.empty{color:var(--muted);text-align:center;padding:40px}
@media print{
:root{--bg:#fff;--paper:#fff;--ink:#1f1b16;--muted:#6b6156;--line:#d9d0bf;--gm:#8a5800;--gm-bg:#fbf5e8;
--sys:#7a3496;--hit:#2f7d32;--miss:#a33;--heal:#1f6fa8;--chip:#f1ebdf;--p0:#2f8a5b;--p1:#2a6fc0;--p2:#9a46b8;--p3:#c26a12;
--shadow:none}
@page{size:A4;margin:14mm 12mm}
body{font-size:12.5px;-webkit-print-color-adjust:exact;print-color-adjust:exact}
.wrap{max-width:none;padding:0}
.toolbar,.live,.eyebrow a,#lightbox,figure.illus details{display:none!important}
body.hide-mech .mech,body.hide-mech .state,body.hide-status .status{display:flex}
h1{font-size:26px}
h2.turn{break-after:avoid;margin-top:18px}
.msg,.mech,.roll,.state,.system,.status,.ending,.card,figure.illus{break-inside:avoid}
.msg.gm .bubble{font-size:13.5px}
figure.illus img{width:auto;max-width:100%;max-height:340px;cursor:default}
}
"""

SCRIPT = """
const body=document.body;
// W podglądach (data:, sandbox) localStorage rzuca wyjątek - wtedy przełączniki działają bez zapamiętywania.
const store={get(k){try{return localStorage.getItem(k);}catch(e){return null;}},
             set(k,v){try{localStorage.setItem(k,v);}catch(e){}}};
for(const [id,cls] of [["t-mech","hide-mech"],["t-status","hide-status"]]){
  const box=document.getElementById(id); if(!box) continue;
  const key="rpg-"+id; if(store.get(key)==="0"){box.checked=false;body.classList.add(cls);}
  box.addEventListener("change",()=>{body.classList.toggle(cls,!box.checked);store.set(key,box.checked?"1":"0");});
}
const lb=document.getElementById("lightbox");
document.querySelectorAll("figure.illus img").forEach(img=>img.addEventListener("click",()=>{
  lb.querySelector("img").src=img.src; lb.classList.add("on");}));
lb.addEventListener("click",()=>lb.classList.remove("on"));
document.addEventListener("keydown",e=>{if(e.key==="Escape")lb.classList.remove("on");});
// Skoki do tur bez nawigacji - działają też w podglądzie pojedynczego pliku (np. panel aplikacji).
document.querySelectorAll("a[href^='#']").forEach(a=>a.addEventListener("click",e=>{
  const target=document.getElementById(a.getAttribute("href").slice(1));
  if(target){e.preventDefault();target.scrollIntoView({behavior:"smooth"});}}));
"""


def _esc(text) -> str:
    return html.escape(str(text if text is not None else ""))


def _rich_text(text: str) -> str:
    """Tekst modelu -> akapity HTML (obsługuje **pogrubienie**)."""
    out = []
    for para in re.split(r"\n\s*\n", (text or "").strip()):
        if not para.strip():
            continue
        escaped = _esc(para.strip())
        escaped = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", escaped)
        out.append("<p>" + escaped.replace("\n", "<br>") + "</p>")
    return "".join(out)


def _roll_class(line: str) -> str:
    low = line.lower()
    if any(w in low for w in ("pudło", "nieudana", "porażka", "nie ma przedmiotu", "odrzuca", "nie może")):
        return "miss"
    if "trafienie" in low:
        return "hit"
    if "sukces" in low or "udana" in low:
        return "success"
    if "używa" in low:
        return "heal"
    return ""


def _icon(icons: dict | None, item: str, cls: str = "") -> str:
    uri = (icons or {}).get(item.strip().lower())
    return f"<img{f' class={cls!r}' if cls else ''} src='{uri}' alt='{_esc(item)}' title='{_esc(item)}'>" if uri else ""


def _roll_html(line: str, icons: dict | None = None) -> str:
    use = parse_line(line)
    marker = (_icon(icons, use.item, "ico") if use else "") or "🎲"
    text = _esc(line)
    text = re.sub(r"(k20=\S+?=\d+ vs (?:AC|DC) \d+)", r"<span class='dice'>\1</span>", text)
    text = re.sub(r"(\d+ obrażeń)", r"<span class='dmg'>\1</span>", text)
    return f"<div class='roll {_roll_class(line)}'>{marker} {text}</div>"


def _fmt_time(iso: str) -> str:
    try:
        return datetime.fromisoformat(iso).strftime("%d.%m.%Y %H:%M")
    except (TypeError, ValueError):
        return iso or ""


class _Palette:
    def __init__(self, players: list[dict]):
        self.index = {p["name"]: i for i, p in enumerate(players)}

    def color(self, speaker: str | None) -> str:
        if speaker == "GM":
            return "var(--gm)"
        if speaker in (None, "", "System"):
            return "var(--sys)"
        if speaker not in self.index:
            self.index[speaker] = len(self.index)
        return f"var(--p{self.index[speaker] % 4})"


def _hp_color(hp: int, max_hp: int) -> str:
    ratio = hp / max_hp if max_hp else 0
    return "var(--hit)" if ratio > 0.6 else "#d39b16" if ratio > 0.3 else "var(--miss)"


def _party(status: dict | None, players: list[dict], palette: _Palette, icons: dict | None = None) -> str:
    if not status:
        return ""
    persona = {p["name"]: p for p in players}
    cards = []
    for p in status.get("players", []):
        info = persona.get(p["name"], {})
        pct = max(0, min(100, round(100 * p["hp"] / p["max_hp"]))) if p["max_hp"] else 0
        state = "" if p["active"] else " · <b style='color:var(--miss)'>nieprzytomny</b>"
        items = ("".join(f"<span class='item'>{_icon(icons, i)}{_esc(i)}</span>" for i in p["inventory"])
                 or "<span class='item'>pusty</span>")
        cards.append(
            "<div class='card'>"
            f"<h3 style='color:{palette.color(p['name'])}'>{_esc(p['name'])}</h3>"
            f"<div class='sub'>{_esc(info.get('class', ''))}{' · ' + _esc(info['traits']) if info.get('traits') else ''}</div>"
            f"<div class='bar'><i style='width:{pct}%;background:{_hp_color(p['hp'], p['max_hp'])}'></i></div>"
            f"<div class='hpnum'>HP {p['hp']}/{p['max_hp']}{state}</div>"
            f"<div class='items'>{items}</div></div>"
        )
    return f"<div class='party'>{''.join(cards)}</div>"


def _status_strip(e: dict) -> str:
    pills = []
    for p in e.get("players", []):
        down = "" if p["active"] else " down"
        pills.append(f"<span class='pill{down}'>{_esc(p['name'])} {p['hp']}/{p['max_hp']}</span>")
    for en in e.get("enemies", []):
        pills.append(f"<span class='pill enemy'>{_esc(en['name'])} {en['hp']}/{en['max_hp']}</span>")
    return f"<div class='status'>{''.join(pills)}</div>" if pills else ""


def _figure(rec: dict) -> str:
    scene = rec.get("scene", {}) or {}
    return (
        "<figure class='illus'>"
        f"<img src='{_esc(rec.get('data_uri') or 'images/' + rec.get('image_file', ''))}' alt='Ilustracja, tura {rec.get('turn', '')}'>"
        f"<figcaption>Ilustracja · tura {rec.get('turn', '')} · ważność sceny {scene.get('importance', '?')}/5"
        f"<details><summary>prompt i seed</summary>{_esc(rec.get('prompt', ''))}<br>seed {rec.get('seed', '?')}</details>"
        "</figcaption></figure>"
    )


def _event_html(e: dict, palette: _Palette, icons: dict | None = None) -> str:
    kind, speaker, text = e.get("type"), e.get("speaker"), e.get("text", "")
    if kind == "phase":
        phase = e.get("phase", "")
        return f"<div class='phase {phase}'>{_esc(PHASE_TITLES.get(phase, text))}</div>"
    if kind == "narration":
        return ("<div class='msg gm'><div class='av' style='background:var(--gm)'>MG</div>"
                f"<div class='bubble'><div class='who'><b style='color:var(--gm)'>Mistrz Gry</b></div>{_rich_text(text)}</div></div>")
    if kind in ("dialog", "action"):
        color = palette.color(speaker)
        if "speech" in e:  # rozmowa swobodna: mówi / robi / pyta MG
            body = f"„{e['speech']}”" if e.get("speech") else ""
            decl = "".join(f"<div class='decl{cls}'><b>{label}</b>{_esc(e[key])}</div>"
                           for key, label, cls in (("deed", "Robi:", ""), ("question", "Pyta MG:", " ask"))
                           if e.get(key))
        else:
            body, declared = split_declared_action(text)
            decl = f"<div class='decl'><b>Deklaracja:</b>{_esc(declared)}</div>" if declared else ""
        label = ("przy stole" if e.get("ooc") else "odruchowo" if e.get("reaction") else
                 "dobija" if e.get("finisher") else "mówi" if kind == "dialog" else "działa")
        if e.get("ooc"):
            body = e.get("speech") or text
        return (f"<div class='msg{' ooc' if e.get('ooc') else ''}'><div class='av' style='background:{color}'>{_esc((speaker or '?')[:1])}</div>"
                f"<div class='bubble'><div class='who'><b style='color:{color}'>{_esc(speaker)}</b> <span>{label}</span></div>"
                f"{_rich_text(body)}{decl}</div></div>")
    if kind == "mechanics":
        return f"<div class='mech'>{''.join(_roll_html(line, icons) for line in e.get('lines', []))}</div>"
    if kind == "state_change":
        return f"<div class='state'>↳ {_esc(speaker)}: {_esc(', '.join(e.get('changes', [])))}</div>"
    if kind == "system":
        return f"<div class='system'>◆ {_esc(text)}</div>"
    if kind == "status":
        return _status_strip(e)
    return ""


def _gear(events: list[dict], icons: dict | None = None) -> str:
    """Moduł „Przedmioty w użyciu”: ikonka, liczba ataków/trafień, zużyć i przekazań, kto używał."""
    summaries = summarize(item_uses(events))
    if not summaries:
        return ""
    cards = []
    for s in summaries:
        facts = []
        if s.attacks:
            facts.append(f"ataki: {s.attacks} (trafienia {s.hits})")
        if s.uses:
            facts.append(f"użyto: {s.uses}×")
        if s.gives:
            facts.append(f"przekazano: {s.gives}×")
        image = _icon(icons, s.item) or "<div class='noimg'>🎒</div>"
        cards.append(f"<div class='it'>{image}<div><b>{_esc(s.item)}</b><span>{' · '.join(facts)}<br>"
                     f"{_esc(', '.join(s.actors))} · od tury {s.first_turn}</span></div></div>")
    return f"<div class='gear'><h2>Przedmioty w użyciu</h2><div class='grid'>{''.join(cards)}</div></div>"


def _stats(events: list[dict]) -> str:
    speakers = Counter(e.get("speaker") for e in events if e.get("type") in ("dialog", "action", "narration"))
    lines = [line for e in events if e.get("type") == "mechanics" for line in e.get("lines", [])]
    attacks = [line for line in lines if "atakuje" in line]
    hits = sum("trafienie" in line for line in attacks)
    downed = sum(" pada" in line for line in lines)
    parts = [", ".join(f"{'Mistrz Gry' if s == 'GM' else _esc(s)} {n}" for s, n in speakers.items())]
    parts.append(f"rzuty: {sum('k20=' in line for line in lines)}")
    if attacks:
        parts.append(f"trafienia: {hits}/{len(attacks)}")
    if downed:
        parts.append(f"powaleni wrogowie: {downed}")
    return "Wypowiedzi: " + " · ".join(p for p in parts if p)


def render_session(meta: dict, events: list[dict], images: list[dict], icons: dict | None = None) -> str:
    """`icons` - ikonki przedmiotów (nazwa małymi literami -> data URI), zob. image_gen.item_icons."""
    players = meta.get("players", [])
    palette = _Palette(players)
    status = meta.get("status", "running")
    running = status == "running"

    by_event: dict[int, list[dict]] = {}
    by_turn: dict[int, list[dict]] = {}
    known_ids = {e["id"] for e in events if e.get("type") == "narration"}
    for rec in images:
        if rec.get("event_id") in known_ids:
            by_event.setdefault(rec["event_id"], []).append(rec)
        else:
            by_turn.setdefault(rec.get("turn", 0), []).append(rec)

    turns: dict[int, list[str]] = {}
    last_status = None
    ending = ""
    for e in events:
        kind = e.get("type")
        if kind == "header":
            continue
        if kind == "status":
            last_status = e
            if e.get("final"):
                continue  # stan końcowy widać w kartach drużyny na górze
        if kind == "ending":
            ending = e.get("text", "")
            continue
        chunk = _event_html(e, palette, icons)
        chunk += "".join(_figure(r) for r in by_event.get(e["id"], []))
        if chunk:
            turns.setdefault(e.get("turn", 0), []).append(chunk)
    for turn, recs in by_turn.items():
        turns.setdefault(turn, []).extend(_figure(r) for r in recs)

    sections = "".join(
        f"<section class='turn' id='tura-{t}'><h2 class='turn'>{'Wstęp' if t == 0 else f'Tura {t}'}</h2>{''.join(chunks)}</section>"
        for t, chunks in sorted(turns.items())
    )
    nav = "".join(f"<a href='#tura-{t}'>{'Wstęp' if t == 0 else t}</a>" for t in sorted(turns))

    models = meta.get("models", {})
    meta_bits = [
        f"styl: {_esc(meta.get('vibe', '-'))}",
        _fmt_time(meta.get("started", "")),
        f"tury: {meta.get('turns', 0)}",
    ]
    if models:
        meta_bits.append(f"GM: {_esc(models.get('gm', '-'))} · gracze: {_esc(', '.join(models.get('players', [])) or '-')}")
    if meta.get("seed") is not None:
        meta_bits.append(f"ziarno kości: {meta['seed']}")

    refresh = f"<meta http-equiv='refresh' content='{REFRESH_SECONDS}'>" if running else ""
    live = (f"<div class='live'>Sesja trwa – strona odświeża się co {REFRESH_SECONDS} s. "
            "Nowe wydarzenia pojawiają się na dole.</div>") if running else ""
    ending_html = f"<div class='ending'>{_esc(ending)}</div>" if ending else ""
    stats = f"<div class='stats'>{_stats(events)}</div>" if events else ""

    return (
        "<!doctype html><html lang='pl'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        f"{refresh}<title>{_esc(meta.get('scenario', 'Sesja'))} – RPGGame</title><style>{CSS}</style></head><body>"
        "<div class='wrap'>"
        "<div class='hero'><div class='eyebrow'><a href='../index.html'>← wszystkie sesje</a> · kronika sesji RPGGame</div>"
        f"<h1>{_esc(meta.get('scenario', 'Sesja'))}</h1>"
        f"<div class='meta'><span class='badge {status}'>{OUTCOME_LABELS.get(status, status)}</span>"
        f"{''.join(f'<span>{b}</span>' for b in meta_bits)}</div>{live}</div>"
        f"{_party(last_status, players, palette, icons)}{_gear(events, icons)}"
        "<div class='toolbar'><label><input type='checkbox' id='t-mech' checked> rzuty i mechanika</label>"
        "<label><input type='checkbox' id='t-status' checked> stan po turze</label>"
        f"<div class='turns'>{nav}</div></div>"
        f"{sections or '<p class=empty>Brak wydarzeń.</p>'}{ending_html}{stats}"
        "</div><div id='lightbox'><img alt=''></div>"
        f"<script>{SCRIPT}</script></body></html>"
    )


def render_index(sessions: list[dict]) -> str:
    cards = []
    for s in sessions:
        status = s.get("status", "running")
        players = ", ".join(p.get("name", "") for p in s.get("players", []))
        cards.append(
            f"<a class='card' href='{_esc(s['folder'])}/session.html'>"
            f"<div><h3>{_esc(s.get('scenario', s['folder']))}</h3>"
            f"<div class='sub'>{_fmt_time(s.get('started', ''))} · styl {_esc(s.get('vibe', '-'))} · {_esc(players)}</div></div>"
            f"<div style='text-align:right'><span class='badge {status}'>{OUTCOME_LABELS.get(status, status)}</span>"
            f"<div class='sub'>tury: {s.get('turns', 0)} · ilustracje: {s.get('images', 0)}</div></div></a>"
        )
    body = "".join(cards) or "<p class='empty'>Brak zapisanych sesji.</p>"
    return (
        "<!doctype html><html lang='pl'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        f"<title>RPGGame – sesje</title><style>{CSS}</style></head><body><div class='wrap'>"
        "<div class='hero'><div class='eyebrow'>RPGGame</div><h1>Zapisane sesje</h1></div>"
        f"<div class='sessions'>{body}</div></div></body></html>"
    )
