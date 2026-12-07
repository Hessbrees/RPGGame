"""Drużyna graczy AI: persony, statystyki walki i ekwipunek startowy (bez zależności od modeli)."""

# Persony graczy wraz ze statystykami walki (skala HP 100) i wyposażeniem startowym.
PLAYER_PRESETS = [
    {
        "persona": {
            "name": "Arin",
            "class": "złodziej",
            "gender": "mężczyzna",
            "traits": "przebiegły, skryty, nie ufa obcym",
            "backstory": "Wychował się na ulicach wielkiego miasta",
        },
        "ac": 13, "attack_bonus": 3, "damage_bonus": 4,
        "inventory": ["sztylet", "pochodnia", "prowiant", "mikstura leczenia"],
    },
    {
        "persona": {
            "name": "Theron",
            "class": "wojownik",
            "gender": "mężczyzna",
            "traits": "odważny, honorowy, lojalny",
            "backstory": "Były żołnierz Zakonu Srebrnego Ostrza",
        },
        "ac": 15, "attack_bonus": 4, "damage_bonus": 6,
        "inventory": ["miecz długi", "pochodnia", "prowiant", "mikstura leczenia"],
    },
    {
        "persona": {
            "name": "Lyra",
            "class": "łowczyni",
            "gender": "kobieta",
            "traits": "spostrzegawcza, cierpliwa, małomówna",
            "backstory": "Tropicielka z pogranicznych puszcz, poluje na bestie dla okolicznych wiosek",
        },
        "ac": 14, "attack_bonus": 4, "damage_bonus": 4,
        "inventory": ["łuk", "sztylet", "prowiant", "mikstura leczenia"],
    },
    {
        "persona": {
            "name": "Brom",
            "class": "kapłan",
            "gender": "mężczyzna",
            "traits": "spokojny, uparty, opiekuńczy",
            "backstory": "Wędrowny kapłan, który opatruje rannych w przydrożnych osadach",
        },
        "ac": 14, "attack_bonus": 2, "damage_bonus": 3,
        "inventory": ["maczuga", "bandaż", "prowiant", "mikstura leczenia"],
    },
]

# Domyślnie gra toczy się w dwójkę; kolejne postacie z listy dochodzą przy --players 3/4
# (każda postać to pełny cykl akcji w rundzie, więc sesja wydłuża się mniej więcej proporcjonalnie).
DEFAULT_PLAYERS = 2
