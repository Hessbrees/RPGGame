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
]
