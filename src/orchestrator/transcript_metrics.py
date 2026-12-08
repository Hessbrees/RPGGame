"""Metryki jakości rozgrywki liczone z transkryptu i logu akcji (bez udziału LLM)."""
import re

# Typowe angielskie słowa funkcyjne, które nie występują w polskim tekście.
ENGLISH_STOPWORDS = frozenset(
    "the and you with was are that his her they this from have for not but will your what when "
    "into their there would about which could said then than them been were just".split()
)
HIT_WORDS = ("trafia", "trafił", "trafiasz", "rani", "przebija", "rozcina", "zadaje", "zraniony", "ugodzony", "kłuje")
MISS_PHRASES = ("nie trafia", "nie trafił", "nie rani", "nie przebija", "nie zadaje", "chybia", "chybił", "pudłuje", "pudłuj")
MISS_WORDS = ("chybia", "chybił", "pudłuje", "mija", "unika", "pudło")
# Wzmianki o własnych rzutach kośćmi (rzuty rozstrzyga system, więc narracja i gracze nie powinni ich podawać).
DICE_MENTION = re.compile(r"\bk\d{1,2}\b|rzut\w*\s+(?:k\d|kości|kostk)|wynik(?:iem)?:?\s*\d+", re.IGNORECASE)


def invented_roll_rate(messages: list[str]) -> float:
    """Odsetek wiadomości, w których model sam podaje wynik rzutu kością (zmyślony, bo rzuty liczy kod)."""
    if not messages:
        return 0.0
    return sum(bool(DICE_MENTION.search(m)) for m in messages) / len(messages)


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def english_word_ratio(text: str) -> float:
    """Udział angielskich słów funkcyjnych w tekście (im niższy, tym lepsza zgodność z poleceniem 'po polsku')."""
    words = _words(text)
    return sum(w in ENGLISH_STOPWORDS for w in words) / len(words) if words else 0.0


def _sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [" ".join(_words(p)) for p in parts if len(_words(p)) >= 4]


def repeated_sentence_rate(messages: list[str]) -> float:
    """Odsetek zdań (min. 4 słowa), które pojawiają się w transkrypcie więcej niż raz."""
    sentences = [s for m in messages for s in _sentences(m)]
    if not sentences:
        return 0.0
    counts: dict[str, int] = {}
    for s in sentences:
        counts[s] = counts.get(s, 0) + 1
    return sum(c for c in counts.values() if c > 1) / len(sentences)


def consecutive_overlap_rate(messages: list[str], threshold: float = 0.6) -> float:
    """Odsetek wiadomości jednego mówcy, które powtarzają poprzednią wiadomość (podobieństwo Jaccarda >= próg)."""
    if len(messages) < 2:
        return 0.0
    repeated = 0
    for previous, current in zip(messages, messages[1:]):
        a, b = set(_words(previous)), set(_words(current))
        if a and b and len(a & b) / len(a | b) >= threshold:
            repeated += 1
    return repeated / (len(messages) - 1)


def contradicts_outcome(narration: str, hit: bool) -> bool:
    """
    Czy narracja przeczy wynikowi rzutu: opisuje trafienie przy pudle albo pudło przy trafieniu.
    Dla trafienia sprawdzamy słowa o pudle, dla pudła - słowa o trafieniu (po usunięciu zwrotów typu "nie trafia").
    """
    text = narration.lower()
    stripped = text
    for phrase in MISS_PHRASES:
        stripped = stripped.replace(phrase, " ")
    says_hit = any(w in stripped for w in HIT_WORDS)
    says_miss = any(w in text for w in MISS_WORDS) or any(p in text for p in MISS_PHRASES)
    return (says_miss and not says_hit) if hit else (says_hit and not says_miss)


def mechanics_contradiction_rate(action_log: list[dict]) -> float | None:
    """Odsetek ataków, przy których GM opisał coś przeciwnego do wyniku z kodu (None, gdy nie było ataków)."""
    attacks = [a for a in action_log if a.get("attacks", 0) > 0]
    if not attacks:
        return None
    wrong = sum(contradicts_outcome(a["narration"], a["hits"] > 0) for a in attacks)
    return wrong / len(attacks)


# Części wiadomości gracza, które nie są wypowiedzią na głos: (robi: ...), (pyta MG: ...), linia AKCJA:.
NOT_SPEECH = re.compile(r"\((?:robi|pyta MG):[^)]*\)|^\s*[*_]*AKCJA[*_]*\s*:.*$", re.IGNORECASE | re.MULTILINE)
# Prawdziwi gracze (transkrypty Critical Role, zbiór CRD3): mediana 6 słów, 46% wypowiedzi ma najwyżej 5 słów.
SHORT_LINE_WORDS = 6


def spoken_words(message: str) -> int:
    """Liczba słów wypowiedzianych przez gracza (bez opisu czynności, pytania do MG i deklaracji akcji)."""
    return len(_words(NOT_SPEECH.sub("", message)))


def _median(values: list[int]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    mid = len(ordered) // 2
    return float(ordered[mid]) if len(ordered) % 2 else (ordered[mid - 1] + ordered[mid]) / 2


def transcript_metrics(message_history: list[dict], action_log: list[dict]) -> dict:
    """Zestaw metryk jakości rozmowy i narracji z jednej sesji."""
    gm = [m["content"] for m in message_history if m.get("speaker") == "GM"]
    players: dict[str, list[str]] = {}
    npc_lines = 0
    for m in message_history:
        if m.get("npc"):
            npc_lines += 1
        elif m.get("type") in {"dialog", "action"}:
            players.setdefault(m["speaker"], []).append(m["content"])
    player_texts = [t for texts in players.values() for t in texts]
    overlaps = [consecutive_overlap_rate(t) for t in players.values() if len(t) >= 2]
    lengths = [spoken_words(t) for t in player_texts]
    return {
        "gm_messages": len(gm),
        "player_messages": len(player_texts),
        "npc_messages": npc_lines,
        "player_words_median": _median(lengths),
        "player_short_share": sum(n <= SHORT_LINE_WORDS for n in lengths) / len(lengths) if lengths else 0.0,
        "gm_words_mean": sum(len(_words(t)) for t in gm) / len(gm) if gm else 0.0,
        "english_ratio_gm": english_word_ratio(" ".join(gm)),
        "english_ratio_players": english_word_ratio(" ".join(player_texts)),
        "repeated_sentence_rate": repeated_sentence_rate(gm + player_texts),
        "invented_rolls_gm": invented_roll_rate(gm),
        "invented_rolls_players": invented_roll_rate(player_texts),
        "player_repeat_rate": sum(overlaps) / len(overlaps) if overlaps else 0.0,
        "mechanics_contradiction_rate": mechanics_contradiction_rate(action_log),
    }
