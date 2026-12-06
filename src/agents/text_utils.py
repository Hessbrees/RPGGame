"""Narzędzia tekstowe dla agentów: wykrywanie powtórzeń (małe modele lubią kopiować całe zdania)."""
import difflib
import re

SENTENCE_SPLIT = re.compile(r"(?<=[.!?…])\s+")
# Zdania krótsze niż tyle znaków ("Co robisz?") wolno powtarzać - to formuły, nie treść.
MIN_SENTENCE_CHARS = 25


# Pismo spoza łacinki (qwen2.5 wtrąca chińskie zdania, czasem cyrylicę).
FOREIGN_SCRIPT = re.compile(r"[Ѐ-ӿ぀-ヿ㐀-鿿가-힯＀-￯]")
ENGLISH_WORDS = re.compile(r"\b(the|and|you|with|is|are|was|his|her|of|your|this|that|their|into)\b", re.IGNORECASE)


def wrong_language(text: str) -> bool:
    """Czy odpowiedź nie jest po polsku: pismo nielacińskie albo wyraźnie angielski tekst."""
    if FOREIGN_SCRIPT.search(text):
        return True
    words = len(text.split())
    return words >= 12 and len(ENGLISH_WORDS.findall(text)) / words > 0.06


def strip_foreign(text: str) -> str:
    """Usuwa zdania z pismem nielacińskim (ostatnia deska ratunku po nieudanej ponownej próbie)."""
    kept = [s for s in SENTENCE_SPLIT.split(text) if not FOREIGN_SCRIPT.search(s)]
    return " ".join(kept).strip() or FOREIGN_SCRIPT.sub("", text).strip()


def repeated_share(text: str, previous, threshold: float = 0.85) -> float:
    """Jaka część zdań (dłuższych niż formułki) powtarza zdania z poprzednich odpowiedzi."""
    seen = [s for p in previous if p for s in SENTENCE_SPLIT.split(p) if len(s) >= MIN_SENTENCE_CHARS]
    sentences = [s for s in SENTENCE_SPLIT.split(text) if len(s) >= MIN_SENTENCE_CHARS]
    if not sentences or not seen:
        return 0.0
    return sum(1 for s in sentences if is_repeat(s, seen, threshold)) / len(sentences)


def similarity(a: str, b: str) -> float:
    """Podobieństwo dwóch tekstów 0..1 (bez wielkości liter i nadmiarowych spacji)."""
    a, b = " ".join(a.lower().split()), " ".join(b.lower().split())
    if not a or not b:
        return 0.0
    return difflib.SequenceMatcher(None, a, b).ratio()


def is_repeat(text: str, previous, threshold: float = 0.7) -> bool:
    """Czy tekst jest (prawie) powtórzeniem któregoś z wcześniejszych."""
    return bool(text) and any(similarity(text, p) >= threshold for p in previous if p)


def drop_repeated_sentences(text: str, previous=(), threshold: float = 0.85) -> str:
    """
    Usuwa zdania, które już padły - wcześniej w tej samej odpowiedzi albo w poprzednich odpowiedziach.
    Zachowuje podział na akapity; gdy wszystko byłoby powtórzeniem, zwraca tekst bez zmian.
    """
    seen = [s for p in previous if p for s in SENTENCE_SPLIT.split(p) if len(s) >= MIN_SENTENCE_CHARS]
    paragraphs = []
    for paragraph in text.split("\n"):
        kept = []
        for sentence in SENTENCE_SPLIT.split(paragraph.strip()):
            if len(sentence) >= MIN_SENTENCE_CHARS and is_repeat(sentence, seen, threshold):
                continue
            kept.append(sentence)
            if len(sentence) >= MIN_SENTENCE_CHARS:
                seen.append(sentence)
        paragraphs.append(" ".join(kept))
    result = re.sub(r"\n{3,}", "\n\n", "\n".join(paragraphs)).strip()
    return result or text.strip()


# Wyciek szablonu czatu: qwen2.5 potrafi dokończyć odpowiedź i zacząć kolejną turę rozmowy
# (linia "user", a pod nią prośba "użytkownika") - wszystko od takiej linii odcinamy.
CHAT_TURN_LEAK = re.compile(
    r"\n\s*(?:<\|im_(?:start|end)\|>\s*)?(?:user|assistant|system|human)\s*:?\s*(?:\n|$)", re.IGNORECASE
)
# Okruchy kodu i znaczników ("stał się.endsWith", "z.ToShorty", "kryj<tag>obem").
CODE_TOKEN = re.compile(r"\.(?:[a-z]+|[A-Z][a-z]+)[A-Z]\w*|<\|?/?[A-Za-z_]{1,20}\|?>")
EMOJI = re.compile("[\U0001F000-\U0001FAFF☀-➿️]")


def strip_artifacts(text: str) -> str:
    """Usuwa techniczne śmieci z odpowiedzi modelu: dopisaną turę rozmowy, fragmenty kodu, emoji."""
    text = CHAT_TURN_LEAK.split(text, maxsplit=1)[0]
    text = EMOJI.sub("", CODE_TOKEN.sub("", text))
    return re.sub(r"[ \t]{2,}", " ", text).strip()
