"""
Pozy postaci z opisu tury jako szkielety OpenPose (mapa sterująca ControlNet).

GLIGEN ustawia postacie we właściwych ramkach, ale prawie zawsze stojące na baczność - "Lyra strzela z łuku" dawało
Lyrę z łukiem opuszczonym przy nodze. Czynność z opisu tury (layout.action_clause) wybiera tu pozę, a jej szkielet
jest rysowany w ramce postaci w formacie OpenPose (18 punktów COCO, kolory kończyn jak w zbiorze treningowym
ControlNet), więc model dostaje gotową sylwetkę: napięty łuk, uniesiony miecz, zasłonę, rzut.
"""
import re

# Punkty OpenPose (COCO 18): 0 nos, 1 szyja, 2-4 prawe ramię/łokieć/nadgarstek, 5-7 lewe, 8-10 prawe
# biodro/kolano/kostka, 11-13 lewe, 14/15 oczy (prawe/lewe), 16/17 uszy.
LIMBS = [(1, 2), (1, 5), (2, 3), (3, 4), (5, 6), (6, 7), (1, 8), (8, 9), (9, 10), (1, 11), (11, 12), (12, 13),
         (1, 0), (0, 14), (14, 16), (0, 15), (15, 17)]
COLORS = [(255, 0, 0), (255, 85, 0), (255, 170, 0), (255, 255, 0), (170, 255, 0), (85, 255, 0), (0, 255, 0),
          (0, 255, 85), (0, 255, 170), (0, 255, 255), (0, 170, 255), (0, 85, 255), (0, 0, 255), (85, 0, 255),
          (170, 0, 255), (255, 0, 255), (255, 0, 170), (255, 0, 85)]
# Lustrzane odbicie (postać zwrócona w lewo): zamiana stron, żeby nadal była widziana od przodu, nie od tyłu.
MIRROR = {2: 5, 3: 6, 4: 7, 8: 11, 9: 12, 10: 13, 14: 15, 16: 17}
MIRROR.update({v: k for k, v in MIRROR.items()})

# Postać zwrócona w prawo (ku wrogom), widziana w 3/4. Współrzędne: x - odległość od środka ramki,
# y - od górnej krawędzi ramki; obie w jednostkach wysokości ramki (ręce mogą z niej wystawać).
STAND: dict[int, tuple[float, float]] = {
    0: (0.025, 0.07), 1: (0.0, 0.15), 2: (-0.065, 0.16), 3: (-0.08, 0.30), 4: (-0.075, 0.43),
    5: (0.065, 0.16), 6: (0.08, 0.30), 7: (0.075, 0.43), 8: (-0.04, 0.50), 9: (-0.045, 0.72),
    10: (-0.05, 0.95), 11: (0.04, 0.50), 12: (0.045, 0.72), 13: (0.05, 0.95), 14: (0.01, 0.055),
    15: (0.04, 0.055), 16: (-0.02, 0.065),
}
_WIDE_LEGS = {9: (-0.07, 0.72), 10: (-0.11, 0.95), 12: (0.07, 0.72), 13: (0.11, 0.95)}
_LUNGE = {9: (-0.08, 0.73), 10: (-0.17, 0.95), 12: (0.12, 0.70), 13: (0.19, 0.95)}
POSES: dict[str, dict[int, tuple[float, float]]] = {
    "stand": {},
    # Broń przed sobą, nogi w rozkroku.
    "ready": {3: (-0.05, 0.29), 4: (0.03, 0.33), 6: (0.11, 0.27), 7: (0.16, 0.29), **_WIDE_LEGS},
    # Cios: przednia ręka z bronią nad głową, wykrok.
    "attack": {6: (0.11, 0.06), 7: (0.07, -0.05), 3: (0.0, 0.28), 4: (0.08, 0.31), **_LUNGE},
    # Zasłona: obie ręce uniesione przed sobą.
    "block": {3: (0.05, 0.25), 4: (0.14, 0.12), 6: (0.13, 0.20), 7: (0.17, 0.07),
              9: (-0.08, 0.73), 10: (-0.13, 0.95), 12: (0.07, 0.72), 13: (0.10, 0.95)},
    # Strzał z łuku: ręka z łukiem wyprostowana przed siebie, cięciwa naciągnięta do policzka.
    "bow": {6: (0.20, 0.165), 7: (0.33, 0.165), 3: (-0.11, 0.16), 4: (0.0, 0.10), **_WIDE_LEGS},
    # Rzut: ręka odchylona do tyłu i w górę, druga wskazuje cel.
    "throw": {3: (-0.12, 0.09), 4: (-0.16, -0.02), 6: (0.12, 0.22), 7: (0.21, 0.24), **_LUNGE},
    # Unik: przykucnięcie z odchyleniem tułowia do tyłu.
    "dodge": {0: (-0.03, 0.20), 1: (-0.05, 0.27), 2: (-0.11, 0.28), 5: (0.02, 0.28), 14: (-0.04, 0.185),
              15: (-0.01, 0.185), 16: (-0.07, 0.195), 3: (-0.16, 0.38), 4: (-0.13, 0.48), 6: (0.10, 0.33),
              7: (0.17, 0.28), 8: (-0.04, 0.58), 11: (0.04, 0.58), 9: (-0.13, 0.75), 10: (-0.15, 0.95),
              12: (0.13, 0.72), 13: (0.15, 0.95)},
    # Czar, modlitwa, leczenie: obie dłonie wyciągnięte przed siebie.
    "cast": {3: (0.03, 0.25), 4: (0.11, 0.19), 6: (0.13, 0.22), 7: (0.22, 0.16)},
}

# Czynność (angielski fragment akcji) -> poza. Kolejność ma znaczenie: "shoots an arrow" to łuk, nie cios.
ACTION_POSES: list[tuple[str, str]] = [
    (r"\b(?:bow|arrows?|shoots?|shooting|aims?|aiming|fires?)\b", "bow"),
    (r"\b(?:throws?|throwing|hurls?|tosses?)\b", "throw"),
    (r"\b(?:blocks?|blocking|parr(?:y|ies)|shields?|defends?|protects?|guards?)\b", "block"),
    (r"\b(?:dodges?|dodging|evades?|ducks?|leaps?|jumps?|rolls?|avoids?)\b", "dodge"),
    (r"\b(?:heals?|healing|casts?|prays?|chants?|spells?|blesses|raises? (?:his|her) (?:hands?|staff))\b", "cast"),
    (r"\b(?:attacks?|strikes?|slash(?:es)?|swings?|charges?|stabs?|lunges?|hits?|cuts?|smashes|fights?|"
     r"thrusts?|bashes)\b", "attack"),
]
# Wrogowie w walce (wilk jest czworonogiem - OpenPose go nie opisze, zostaje bez szkieletu).
ENEMY_POSES = {"goblin": "attack", "szkielet": "attack", "bandyta": "attack", "troll": "ready",
               "widmo": "cast", "strażnik": "ready"}


def pose_for(figure, in_combat: bool) -> str | None:
    """Nazwa pozy dla ramki (layout.Figure); None - bez szkieletu (leżący bohater, wilk)."""
    if figure.lying:
        return None
    if figure.kind != "hero":
        return ENEMY_POSES.get(figure.kind)
    action = getattr(figure, "action", "") or ""
    for pattern, pose in ACTION_POSES:
        if re.search(pattern, action, re.IGNORECASE):
            return pose
    return "ready" if in_combat else "stand"


def keypoints(pose: str, box, width: int, height: int, facing_right: bool = True) -> dict[int, tuple[float, float]]:
    """Punkty szkieletu w pikselach obrazu (width x height) dla ramki `box` (0-1)."""
    x0, y0, x1, y1 = box
    unit = (y1 - y0) * height
    center = (x0 + x1) / 2 * width
    points = {**STAND, **POSES[pose]}
    if not facing_right:
        points = {MIRROR.get(i, i): (-x, y) for i, (x, y) in points.items()}
    return {i: (center + x * unit, y0 * height + y * unit) for i, (x, y) in points.items()}


def draw_pose_map(figures, size: tuple[int, int], in_combat: bool, region=None):
    """
    Mapa OpenPose (czarne tło, kolorowe kończyny) dla wszystkich ramek z pozą. `region` (x0, y0, x1, y1 w pikselach
    obrazu `size`) - tylko wycinek, np. wokół jednej postaci w przebiegu na postać.
    Zwraca (obraz PIL, liczba narysowanych szkieletów).
    """
    from PIL import Image, ImageDraw

    width, height = size
    rx0, ry0, rx1, ry1 = region or (0, 0, width, height)
    canvas = Image.new("RGB", (rx1 - rx0, ry1 - ry0), "black")
    draw = ImageDraw.Draw(canvas)
    drawn = 0
    for figure in figures:
        pose = pose_for(figure, in_combat)
        if pose is None:
            continue
        points = keypoints(pose, figure.box, width, height, facing_right=figure.kind == "hero")
        points = {i: (x - rx0, y - ry0) for i, (x, y) in points.items()}
        stick = max(2, round((figure.box[3] - figure.box[1]) * height / 90))
        for color, (a, b) in zip(COLORS, LIMBS):
            if a in points and b in points:
                draw.line([points[a], points[b]], fill=tuple(int(c * 0.6) for c in color), width=stick * 2)
        for i, (x, y) in points.items():
            draw.ellipse([x - stick, y - stick, x + stick, y + stick], fill=COLORS[i])
        drawn += 1
    return canvas, drawn
