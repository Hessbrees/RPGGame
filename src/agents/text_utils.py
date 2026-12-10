"""Narzędzia tekstowe dla agentów: wykrywanie powtórzeń (małe modele lubią kopiować całe zdania)."""
import difflib
import re
from collections import Counter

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


def clip_words(text: str, max_words: int) -> str:
    """
    Skraca wypowiedź do `max_words` słów, zachowując całe zdania. Gdy już pierwsze zdanie jest za długie,
    tnie je po przecinku (albo po prostu po limicie słów). Modele rozpisywały się na 30-40 słów tam,
    gdzie gracz przy stole rzuca krótki komentarz.
    """
    text = " ".join(text.split())
    if max_words <= 0 or len(text.split()) <= max_words:
        return text
    kept: list[str] = []
    for sentence in SENTENCE_SPLIT.split(text):
        if len(" ".join(kept + [sentence]).split()) > max_words:
            break
        kept.append(sentence)
    if kept:
        return " ".join(kept)
    words = text.split()[:max_words]
    head = " ".join(words)
    comma = head.rfind(",")
    if comma > len(head) // 2:
        return head[:comma] + "…"
    return head.rstrip(",;:-–") + "…"


# Fragmenty wiadomości przy stole: „wypowiedź”, (robi: ...), (pyta MG: ...).
TABLE_PARTS = re.compile(r"„([^”]+)”|\((?:robi|pyta MG): ([^)]+)\)")
TABLE_NOTES = re.compile(r"\((?:robi|pyta MG):[^)]*\)")
MIN_ECHO_CHARS = 12
QUOTE_WITH_LABEL = re.compile(r'(?:[^\W\d_][\w ]{0,29}:\s*)?(?:„([^”]+)”|"([^"\n]+)"|“([^”]+)”)')


def _norm(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", text.lower()).split())


def drop_table_echo(text: str, table: str) -> str:
    """
    Usuwa z narracji GM zdania, które przepisują słowa graczy albo NPC z bieżącej rundy. Modele cytowały
    całą rundę z etykietami ("Arin: „…” (robi: …)") zamiast opisać, co dzieje się w świecie.
    Gdy usunięte byłoby wszystko, zwraca tekst bez samych notatek (robi: / pyta MG:).
    """
    parts = [_norm(p) for groups in TABLE_PARTS.findall(table) for p in groups if len(p) >= MIN_ECHO_CHARS]
    text = TABLE_NOTES.sub("", text)

    def echoed(quote: str) -> bool:
        q = _norm(quote)
        return len(q) >= 4 and any((len(q) >= 8 and (q in p or p in q)) or similarity(q, p) >= 0.75 for p in parts)

    # Cytat z rundy razem z etykietą mówiącego ("Arin: „…”", "Ona mruczy: „…”") znika w całości,
    # także gdy obejmuje kilka zdań.
    text = QUOTE_WITH_LABEL.sub(lambda m: " " if echoed(next(g for g in m.groups() if g)) else m.group(0), text)
    if not parts:
        return re.sub(r"[ \t]{2,}", " ", text).strip()
    paragraphs = []
    for paragraph in text.split("\n"):
        kept = [s for s in SENTENCE_SPLIT.split(paragraph.strip())
                if not (s and any(p in _norm(s) or similarity(_norm(s), p) >= 0.75 for p in parts))]
        paragraphs.append(" ".join(kept))
    result = re.sub(r"\n{3,}", "\n\n", "\n".join(paragraphs)).strip()
    return result or re.sub(r"[ \t]{2,}", " ", text).strip()


def drop_lines_for(text: str, names: list[str]) -> str:
    """
    Usuwa kwestie, które narrator wkłada w usta podanym postaciom ("Arin, z surową miną, pyta: „…”").
    Gracze i NPC mówią sami - GM wymyślał im całe dialogi. Cytat może obejmować kilka zdań.
    Gdy usunięte byłoby wszystko, zwraca tekst bez zmian.
    """
    names = [re.escape(n) for n in names if n]
    if not names:
        return text
    # Imię także wersalikami ("ARIN: „…”") - tak model zapisywał całe dialogi drużyny.
    who = rf"\b(?i:{'|'.join(names)})\b"
    quote = r"(?:„[^”]*”|\"[^\"\n]*\"|“[^”]*”)"
    plain = r"[^.!?\n„\"“]*"
    pattern = re.compile(
        # "Arin, z surową miną, pyta: „…”(, dodaje.)" albo "„…”, powiedział Theron."
        rf"{plain}{who}{plain}{quote}(?:\s*,{plain})?[.!?…]?|{quote}\s*,{plain}{who}{plain}[.!?…]?"
    )
    # Kwestia z etykietą, ale bez cudzysłowu: "Theron: Przygotowuję się do obrony." (jedno zdanie).
    # Najpierw etykiety (cytaty z etykietą zostają dla drugiego wzorca, który zna ich granice).
    label = re.compile(rf"(?:^|(?<=\n)|(?<=[.!?…”\"]\s))[*_]*{who}[*_]*\s*:[ \t]*(?![\s„\"“])[^.!?\n]*[.!?…]?")
    result = pattern.sub(" ", label.sub(" ", text))
    result = re.sub(r"[ \t]{2,}", " ", result)
    result = re.sub(r"\n{3,}", "\n\n", "\n".join(line.strip() for line in result.split("\n"))).strip()
    return result or text


# Wtrącenie, które zostaje po usuniętym cytacie: "…niespodzianki. zauważyła Lyra. Arin…" albo
# "dodał, przeszukując okoliczność." Prawdziwe zdanie nie zaczyna się małą literą od czasownika mówienia.
SPEECH_TAG = re.compile(
    r"(?:^|(?<=\n)|(?<=[.!?…]\s))(?:"
    r"(?:dodał|powiedział|rzekł|odparł|odpowiedział|zauważył|powtórzył|zapytał|spytał|stwierdził|wtrącił|"
    r"rzucił|zawołał|przyznał|ostrzegł|zażądał)a?|"
    r"(?:mrukn|szepn|krzykn|warkn|sykn|burkn|westchn)(?:ął|ęła)|"
    r"mówi|dodaje|pyta|odpowiada|powtarza|szepcze|mruczy|krzyczy|warczy|syczy"
    r")\b[^.!?\n]*[.!?…]?[ \t]*"
)


def drop_dangling_tags(text: str) -> str:
    """Usuwa osierocone wtrącenia po wyciętych kwestiach ("zauważyła Lyra.", "powtórzyła, starając się…")."""
    result = SPEECH_TAG.sub("", text)
    result = re.sub(r"[ \t]{2,}", " ", result)
    result = re.sub(r"\n{3,}", "\n\n", "\n".join(line.strip() for line in result.split("\n"))).strip()
    return result or text


# Natrętne zwroty (MG pisał „z trudem” 25 razy na sesję) - liczone na całych opisach.
WORD = re.compile(r"[^\W\d_]+")
# Słowa bez treści (nie liczą się do natrętnych zwrotów ani do dopasowania pytania z odpowiedzią).
STOPWORDS = frozenset(
    "i w z na do się nie to że a o od po za jak ale co jest jego jej ich ten ta te tym tej go mu już "
    "czy przez przy dla tak jeszcze tylko jakby który która które gdy kiedy oraz lub też by był była było "
    "są jest mnie mi ci cię was wam nas nam ty ja on ona oni my wy sobie swoje swoją swój swoim swojej".split()
)


def _words(text: str) -> list[str]:
    return [w.lower() for w in WORD.findall(text or "")]


def proper_nouns(texts: list[str]) -> set[str]:
    """Słowa pisane wielką literą w środku zdania (imiona, nazwy wrogów) - to nie są natrętne zwroty."""
    names = set()
    for text in texts:
        for match in re.finditer(r"(?<![.!?…:\n„\"])\s+([A-ZĄĆĘŁŃÓŚŹŻ][^\W\d_]+)", text):
            names.add(match.group(1).lower())
    return names


def phrase_counts(texts: list[str], sizes: tuple[int, ...] = (2, 3), exclude: set[str] | None = None) -> Counter:
    """W ilu tekstach pojawia się dany zwrot (2-3 słowa, co najmniej jedno z treścią, bez imion z `exclude`)."""
    counts: Counter = Counter()
    exclude = exclude or set()
    for text in texts:
        words = _words(text)
        seen = set()
        for n in sizes:
            for i in range(len(words) - n + 1):
                gram = words[i:i + n]
                if any(w in exclude for w in gram):
                    continue
                if all(w in STOPWORDS for w in gram) or not any(len(w) >= 4 and w not in STOPWORDS for w in gram):
                    continue
                if gram[0] in STOPWORDS and gram[-1] in STOPWORDS:
                    continue
                seen.add(" ".join(gram))
        counts.update(seen)
    return counts


# Formułki prowadzenia stołu ("co robisz?", "twój ruch") wolno powtarzać - to nie jest natrętny styl.
TABLE_FORMULAS = ("co robisz", "a ty", "twój ruch", "co robicie")


def overused_phrases(texts: list[str], min_count: int = 5, limit: int = 8) -> list[tuple[str, int]]:
    """Zwroty powtarzane w wielu opisach (bez krótszych zwrotów zawartych w dłuższych o tej samej liczbie)."""
    counts = phrase_counts(texts, exclude=proper_nouns(texts))
    frequent = [(p, c) for p, c in counts.most_common()
                if c >= min_count and not any(f in p for f in TABLE_FORMULAS)]
    kept: list[tuple[str, int]] = []
    for phrase, count in frequent:
        if any(phrase in other and count <= other_count for other, other_count in kept):
            continue
        kept.append((phrase, count))
    return kept[:limit]


# Ollama przerywa generowanie, gdy model wpadnie w pętlę ("token repeat limit reached", HTTP 500) - wtedy
# pytamy jeszcze raz z prośbą o krótką odpowiedź, a gdy i to się nie uda, zwracamy pusty tekst, zamiast
# przerywać całą sesję. Brak połączenia z Ollamą nadal przerywa grę (to nie jest chwilowy błąd modelu).
LOOP_RETRY_NOTE = "\n\n(Odpowiedz krótko, własnymi słowami, bez powtarzania tych samych słów.)"


def _is_model_abort(exc: Exception) -> bool:
    status = getattr(exc, "status_code", None)
    return type(exc).__name__ == "ResponseError" and (status is None or status >= 500)


def safe_complete(llm, prompt: str) -> str:
    """`llm.complete` odporne na przerwane generowanie (pętla powtórzeń modelu)."""
    for attempt in range(2):
        try:
            return str(llm.complete(prompt if attempt == 0 else prompt + LOOP_RETRY_NOTE))
        except Exception as exc:
            if not _is_model_abort(exc):
                raise
    return ""
