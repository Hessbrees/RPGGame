# RPGGame

Silnik sesji RPG oparty na AI – analiza porównawcza zdolności narracyjnych i decyzyjnych modeli językowych w symulowanym środowisku gier fabularnych. Wykorzystuje **LlamaIndex**, **Ollama** i **ChromaDB**. Przebieg rozgrywki może być ilustrowany obrazami generowanymi przez model dyfuzyjny (**Stable Diffusion 1.5 + LoRA**).

## Architektura

```
main.py
└── GameOrchestrator              ← orkiestrator rozgrywki
    ├── Agenty LLM
    │   ├── GameMasterAgent       ← LLM jako Mistrz Gry (narracja, NPC, tempo)
    │   └── PlayerAgent           ← LLM jako Gracz (persona, decyzje, dialog)
    ├── Moduły RAG
    │   ├── LoreRAG               ← Lore master – opisy świata, bóstwa, legendy
    │   ├── NpcRAG                ← postacie NPC, dialogi, misje
    │   ├── JudgeRAG              ← Sędzia – zasady gry, profil vibe gracza
    │   ├── CombatRAG             ← zasady walki i bestiariusz
    │   └── ChronicleRAG          ← Kronikarz – pamięć fabuły, toolcalling, kompresja
    ├── Reranker                  ← hybrydowy (wektor + słowa kluczowe) w każdym RAG: pobiera 6 fragmentów, zostawia 3
    ├── Mechanika (kod)           ← kości k20, ataki, wrogowie, ekwipunek, trudność dynamiczna; GM tylko opisuje wynik
    ├── IllustrationPipeline      ← ilustracje z przebiegu gry (opcjonalne, --illustrate)
    │   ├── SceneDirector         ← LLM: polskie zdarzenia → opis sceny (JSON, EN) + ocena ważności
    │   ├── PromptBuilder         ← scena + karty postaci + stały blok stylu (budżet 75 tokenów CLIP)
    │   ├── ImageGenerator        ← Stable Diffusion 1.5 (diffusers) + adaptery LoRA
    │   └── Gallery               ← zapis PNG, index.jsonl, galeria HTML
    ├── GameState                 ← stan gry, tury, poziom trudności, wrogowie (NpcState), tajne notatki GM
    └── SessionLog                ← terminal (rich) + zapis sesji (events.jsonl, raport HTML)
```

## Struktura projektu

```
src/
├── orchestrator/
│   ├── game_orchestrator.py  ← pętla sesji (run_session), starcia, szyna komunikatów
│   ├── metrics.py            ← liczniki mechaniki z sesji
│   └── transcript_metrics.py ← metryki jakości transkryptu (język, powtórzenia, zgodność z rzutami)
├── rags/
│   ├── base_rag.py
│   ├── lore_rag.py
│   ├── npc_rag.py
│   ├── judge_rag.py
│   ├── combat_rag.py
│   ├── chronicle_rag.py
│   └── reranker.py
├── agents/
│   ├── game_master_agent.py
│   └── player_agent.py
├── game_state/
│   ├── game_state.py         ← PlayerState, NpcState, GameState
│   ├── mechanics.py          ← kości, ataki, testy, szablony wrogów
│   ├── combat.py             ← klasyfikacja i rozstrzyganie akcji, tura wrogów, trudność dynamiczna
│   ├── party.py              ← drużyna: persony, statystyki i ekwipunek startowy
│   ├── scenario.py           ← wczytywanie scenariuszy i profili vibe z data/
│   ├── npcs.py               ← profile postaci niezależnych z data/npcs/npcs.md
│   └── state_updater.py      ← parser odpowiedzi arbitra, stosowanie zmian HP/ekwipunku, filtr narracji
├── session/
│   ├── log.py                ← SessionLog: jedno wejście dla zdarzeń (terminal + zapis)
│   ├── console.py            ← kolorowy terminal (rich) albo zwykły tekst przy przekierowaniu do pliku
│   ├── recorder.py           ← folder sesji: events.jsonl, session.json, session.html, spis sesji
│   ├── report.py             ← raport HTML sesji (ze stylem do druku) i strona ze spisem sesji
│   └── pdf.py                ← zapis raportu do PDF (Edge/Chrome w trybie bez okna)
├── launcher.py               ← okno startowe (tkinter): parametry sesji i start gry
└── image_gen/
    ├── config.py             ← konfiguracja (zmienne IMAGE_*)
    ├── scene_director.py
    ├── character_sheets.py   ← stałe opisy wizualne postaci, modyfikatory z HP
    ├── prompt_builder.py
    ├── image_generator.py
    ├── gallery.py
    ├── pipeline.py
    └── evaluation.py         ← CLIP Score, spójność (DINOv2/CLIP), bootstrap

scripts/
├── prepare_dataset.py        ← przygotowanie zbioru treningowego LoRA
├── train_lora.py             ← trening LoRA stylu (własna pętla, walidacja, CLIP Score)
├── run_experiments.py        ← eksperyment ilustracji (LLM × kontekst × LoRA)
├── run_game_experiments.py   ← porównanie modeli w rolach GM i gracz
├── human_eval.py             ← ocena ludzka obrazów (ankieta HTML + analiza)
└── plot_results.py           ← wykresy do opracowania (outputs/figures/)

tests/                      ← testy jednostkowe z atrapą LLM (pytest, bez Ollamy); tests/live – testy na żywo (RPG_LIVE_TESTS=1)

data/
├── lore/               ← opisy świata, frakcje, klimat polityczny
├── npcs/               ← profile NPC: charakter, sposób mówienia, cele, wiedza, sekret
├── rules/              ← podręcznik zasad (dla Sędziego RAG)
├── combat/             ← zasady walki i bestiariusz (dla CombatRAG)
├── scenarios/          ← scenariusze (las_szeptow, ruiny_elderath): wstęp, cel, spotkania, wskazówki dla GM
├── chronicle/          ← dziennik bieżącej sesji (journal.json); archiwum poprzednich sesji w archive/
├── random_tables/      ← tabele losowych wydarzeń, nagród, imion NPC
├── player_preferences/ ← profile vibe rozgrywki (trafiają do promptu GM)
├── training/           ← zbiór treningowy LoRA (metadata.jsonl, podział train/val)
└── evaluation/         ← scenes.json: 24 sceny z opisem referencyjnym do ewaluacji

outputs/                ← generowane: sessions/ (raporty sesji z ilustracjami), lora/ (wagi), experiments/ (wyniki), figures/ (wykresy)
```

## Wymagania

- Python 3.10+
- [Ollama](https://ollama.ai/) z zainstalowanymi modelami:
  - `ollama pull llama3`
  - `ollama pull nomic-embed-text`
- Do ilustracji (opcjonalnie): karta NVIDIA z CUDA (testowane na 6 GB VRAM – RTX 4050 Laptop) i PyTorch z CUDA
- Do porównania modeli w eksperymencie: `ollama pull qwen2.5:7b` oraz `ollama pull mistral`

## Instalacja

```bash
python -m venv .venv
.venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu128   # PyTorch z CUDA (tylko dla ilustracji)
pip install -r requirements.txt
cp .env.example .env
```

## Uruchomienie

**Okno startowe:** dwuklik na `RPGGame.cmd` (albo `python -m src.launcher`). W formularzu wybierasz scenariusz, styl, liczbę tur i graczy, modele Mistrza Gry i każdego gracza (lista z Ollamy), ilustracje, ziarno kości oraz opcje (raport w przeglądarce, PDF, kontynuacja dziennika, zwykły tekst). „Rozpocznij grę” uruchamia `main.py` z tymi parametrami w osobnym oknie konsoli, które po grze czeka na Enter. Pod formularzem widać odpowiadającą komendę. Ostatnie ustawienia zapisują się w `.launcher_settings.json`, a przyciski otwierają ostatni raport i spis sesji.

Z linii poleceń:

```bash
python main.py
```

Z ilustracjami:

```bash
python main.py --illustrate deferred --lora outputs/lora/style_r16/best --turns 6
```

| Opcja | Opis |
|-------|------|
| `--illustrate off\|inline\|deferred` | `inline` – obraz zaraz po zdarzeniu; `deferred` – kolejka renderowana po sesji (oszczędza VRAM) |
| `--lora ŚCIEŻKA` | wagi LoRA (można podać wielokrotnie) |
| `--turns N` | maksymalna liczba tur (domyślnie 10) |
| `--gm-model MODEL` | osobny model Ollama dla Mistrza Gry (domyślnie `OLLAMA_MODEL`) |
| `--player-model MODEL...` | model dla graczy: jeden dla wszystkich albo dwa (Arin, Theron) |
| `--keep-journal` | nie archiwizuj dziennika poprzedniej sesji, dopisuj do niego |
| `--vibe STYL` | `chaotyczna`, `trudna`, `spokojna`, `zrównoważona` (domyślnie) |
| `--scenario NAZWA` | scenariusz z `data/scenarios/` (domyślnie `las_szeptow`); lista: `--list-scenarios` |
| `--players 1-4` | liczba graczy AI (Arin, Theron, Lyra, Brom – w tej kolejności) |
| `--random-party` | losowy skład drużyny: `--players` postaci spośród czterech (z `--seed` powtarzalny) |
| `--party IMIĘ...` | wybrane postacie, np. `--party Lyra Brom` |
| `--seed N` | ziarno rzutów kośćmi (powtarzalna mechanika; modele LLM nie są ziarnowane) |
| `--debug-hang S` | po zakończeniu gry zrzuca stosy wątków, jeśli proces nie wyjdzie w S sekund |
| `--no-open` | nie otwieraj raportu sesji w przeglądarce po grze (domyślnie raport się otwiera) |
| `--no-pdf` | nie zapisuj raportu do PDF (domyślnie `session.pdf` powstaje obok `session.html`) |
| `--plain` | zwykły tekst w terminalu zamiast kolorowych paneli |

Okno kontekstu modeli ustawia `OLLAMA_CONTEXT_WINDOW` (domyślnie 8192; bez tego qwen2.5 i mistral dostają 32k tokenów i nie mieszczą się w 6 GB VRAM). `OLLAMA_MAX_TOKENS` (domyślnie 800) ogranicza długość odpowiedzi - qwen2.5 potrafił wpaść w pętlę i generować aż do przekroczenia czasu zapytania. Domyślny model to `qwen2.5:7b` (najlepszy polski i najmniej wymyślonych wrogów w porównaniu z llama3 i mistral). Przykład z różnymi modelami: `python main.py --gm-model qwen2.5:7b --player-model llama3 mistral`. Ollama sama wymienia modele w pamięci GPU, więc przy 6 GB VRAM każda zmiana modelu w trakcie tury chwilę trwa.

### Przebieg rozgrywki

- **Sceny:** przygoda to ciąg scen (`## Sceny` w scenariuszu): eksploracja, spotkanie, walka, odpoczynek, finał. Scena ma opis (MG opisuje wejście w nowe miejsce), tropy (MG pokazuje je po jednym – po udanym teście, pytaniu albo czasem sam z siebie), wrogów (opcjonalnie), sposób ich ominięcia (skradanie, przekonanie, przekupstwo, odwrócenie uwagi – test k20 vs DC; porażka sprowokuje walkę), postać niezależną i – w finale – cel (np. rozbić kamień szeptów; czynność musi pasować do czasowników i obiektu celu, a strażnik celu nie pozwoli go tknąć bez walki). Długość sceny jest losowana z przedziału zależnego od jej rodzaju. MG kończy odpowiedź znacznikiem `DALEJ: ROZMOWA`, `STARCIE` albo `RUSZAMY` (drużyna idzie do następnej sceny). Po ciężkiej walce (drużyna poniżej 60% zdrowia albo ktoś nieprzytomny) system wstawia postój: każdy odzyskuje trochę sił, a nieprzytomni wracają do gry.
- **Rozmowa swobodna (jak przy stole):** w każdej rundzie kod losuje, ile padnie wypowiedzi (wokół liczby graczy – raz jedna, raz prawie dwa razy więcej) i kto mówi: gaduły częściej, ten, kto właśnie mówił, rzadko, zagadnięty po imieniu zwykle odpowiada, a NPC wtrąca się, gdy ktoś się do niego zwróci. Co gracz robi w wypowiedzi (zaczepka, plan, wsparcie, obserwacja, żart, pytanie do MG, osobisty cel, rozmowa z NPC, odpowiedź towarzyszowi, reakcja na ranę) losuje kod z wag persony zmienianych przez sytuację; czasem gracz tylko coś robi i nic nie mówi. Gracz odpowiada w liniach `MÓWIĘ:` / `ROBIĘ:` / `PYTAM MG:`; długość wypowiedzi jest losowana (do 8, 16 albo 30 słów) z wagami zależnymi od gadatliwości. Uzasadnienie: [ANALIZA_SESJI_RPG.md](ANALIZA_SESJI_RPG.md). Gdy w scenie czai się zagrożenie, które da się ominąć, gracze czasem sami to proponują i próbują (złodziej i tropicielka często, wojownik rzadko; po pierwszej zapowiedzi MG częściej) – czynność rozpoznają rdzenie słów sposobu ominięcia, a zasadzka („zakradam się i atakuję”) zaczyna walkę. Czynności niepewne rozstrzyga test k20, atak w obecności zagrożenia od razu zaczyna walkę, a mikstura czy bandaż leczą także poza walką. Na pytanie MG czasem odpowiada od razu, w środku rundy; reszta pytań trafia do jego odpowiedzi na koniec rundy jako ponumerowana lista. MG opisuje skutki czynności (długość zależy od tego, ile się działo), czasem kończy pytaniem do postaci, która mówiła najmniej, i dostaje listę zwrotów, których ostatnio nadużywa. Po rzucie 20 albo 1 (i rzadko bez powodu) ktoś rzuca kwestię poza postacią („przy stole”). Wskaźniki naturalności sesji liczy `python -m scripts.session_naturalness --last 2`.
- **Drużyna:** każdy gracz wie, kto jest w drużynie i że sobie ufacie, a w starciu widzi „walczysz ramię w ramię z …” (cechy w rodzaju „nie ufa obcym” nie dotyczą towarzysza).
- **Starcie (tryb turowy):** gracz kończy odpowiedź linią `AKCJA: ...`, a GM-LLM klasyfikuje tylko tę deklarację (atak, obrona, przedmiot, ucieczka, sprawdzenie). **Kod rozstrzyga akcję**: rzut k20 + bonus vs AC, obrażenia zależne od broni z ekwipunku, tura wrogów, leczenie miksturą (także towarzysza wskazanego w treści akcji – mikstura stawia na nogi nieprzytomnego), podanie przedmiotu towarzyszowi (przedmiot naprawdę zmienia właściciela). Atak na sojusznika jest odrzucany, użycie przedmiotu, którego gracz nie ma, nie działa. Mikstura podana komuś z pełnym HP trafia do najbardziej rannego członka drużyny (także nieprzytomnego); gdy nikt nie jest ranny, nie jest zużywana. GM dostaje wynik jako wiążący fakt razem z werdyktem słownym („AKCJA UDANA – cios trafił, Widmo jest ranny, ale ŻYJE…”, „Wilk atakuje Therona i CHYBIA…”; akcja bez mechaniki dostaje „BRAK SKUTKU MECHANICZNEGO”), listą wrogów obecnych na scenie (z opisem, czym walczą) i słownym stanem bohaterów („ranny, przytomny, walczy dalej”), po czym tylko go opisuje (prompty zabraniają mu i graczom podawania własnych wyników rzutów); w konsoli widać linie `[Mechanika]`. Życie wrogów zależy od wielkości drużyny (szablony są dla czterech bohaterów; przy dwóch graczach wrogowie mają 60% HP). Wróg, który straci połowę HP albo zobaczy, jak pada towarzysz, sprawdza morale (k20 vs próg: gobliny 12, wilk 11, bandyci 10, troll 7; nieumarli i konstrukty walczą do końca) – złamany ucieka, a gobliny i bandyci czasem się poddają. Starcie trwa do pokonania albo złamania wrogów; po 6 rundach wycofują się tylko wrogowie, którzy przegrywają (mają mniejszą część HP niż drużyna) – wygrywający potwór walczy dalej, więc ucieczka bossa nie zamienia porażki w zwycięstwo, po czym trudność jest korygowana (0,5–2,0) zależnie od kondycji graczy.
- **Stan:** HP, ekwipunek i `active` zmienia kod. W starciu (i przy każdej akcji z mechaniką) stan zmienia wyłącznie kod – arbiter-LLM nie jest wtedy wywoływany (tworzył przedmioty z niczego). Poza starciem arbiter ustala skutki opisu GM (np. pułapka, znaleziony przedmiot).
- **Spójność narracji:** tajne notatki scenariusza GM dostaje tylko w rozmowie swobodnej (w walce zdradzał je wprost), i to po kawałku: zdania o wrogach, których drużyna jeszcze nie spotkała, są ukryte (notatki piszemy jednym faktem na zdanie). Odpowiedź GM, która jest prawie kopią jednej z 4 poprzednich, jest generowana ponownie, a zdania powtórzone słowo w słowo są usuwane; gracz, który powtarza własne słowa albo kwestię towarzysza (z ostatnich 6 kwestii drużyny), zaczyna tak samo jak niedawne kwestie („Znowu krwawi…”), mówi o sobie po imieniu albo zwraca się do NPC, który już odszedł, też dostaje jedną ponowną próbę (zwrot do samego siebie na początku kwestii jest potem usuwany). Odpowiedź z chińskimi lub angielskimi wtrąceniami jest generowana ponownie (potem obce zdania są usuwane); usuwane są też linie przepisane z promptu, dopisana tura czatu (`user`), okruchy kodu i emoji. GM zna płeć bohaterów, a gracze w walce dostają imiona wrogów i podpowiedź, gdy tylko się bronią. Narracja GM jest przycinana do pełnych zdań (60 słów w walce, 90 w rozmowie), a usuwane są z niej cytaty z bieżącej rundy i kwestie dopisane bohaterom lub NPC (także z etykietą bez cudzysłowu: „Theron: …”, „ARIN: …”) oraz osierocone wtrącenia po wyciętych cytatach („zauważyła Lyra.”) – gracze i NPC mówią sami.
- **Charaktery postaci:** persony graczy (`src/game_state/party.py`) mają cechy, sposób mówienia, wadę, przykładową kwestię i gadatliwość (Arin: cyniczny i chciwy, Theron: porywczy i rozkazujący, Lyra: zimna i małomówna, Brom: zrzędliwy fanatyk). Prompt gracza pozwala kpić, kląć, sprzeczać się z drużyną i grozić wrogom; zabrania tylko szkodzenia towarzyszom.
- **Postacie niezależne (NPC):** scena w scenariuszu mówi, kto w niej czeka (`- NPC: Szeptucha Maru`); starszy format `## Postacie niezależne` (`- po 1. starciu: …`) nadal działa. Profil postaci z `data/npcs/npcs.md` (usposobienie, charakter, sposób mówienia, czego chce, co wie, sekret) wczytuje `src/game_state/npcs.py`. MG przedstawia NPC, który zaczepia drużynę, a potem odzywa się w środku rundy, gdy ktoś się do niego zwróci. Ma losowaną cierpliwość (3–6 kwestii) – potem odchodzi sam; odchodzi też wcześniej, gdy sprawa jest załatwiona, gdy drużyna rusza dalej albo gdy zaczyna się walka. Nie pomaga za darmo: model grający NPC dostaje jego wiedzę dopiero wtedy, gdy drużyna coś zaoferuje (złoto, jedzenie, przysługę) albo przejdzie test w tej rundzie, a sekretu nie zdradza wcale. Gdy NPC odejdzie, gracze i GM dostają informację, że go już nie ma, a kwestie, które GM dopisałby nieobecnemu, są usuwane. Nie walczy (wrogów nadal wprowadza tylko system walki).
- **Walka:** kolejność ustala inicjatywa (k20 + premia) losowana na każde starcie. Gracz nie mówi co turę (czasem tylko działa), a gdy pada towarzysz, ktoś odruchowo reaguje, a pozostali dostają to jako najważniejszą rzecz w swojej turze (podobnie wróg, którego postać nienawidzi). Po powaleniu wroga MG często pyta „jak go wykańczasz?”, a opis ciosu należy do gracza. Opis pudła to jedno zdanie, trafienia jedno-dwa.
- **Nie każda walka musi się odbyć:** zagrożenie można ominąć (skradanie, przekonanie, przekupstwo), a wrogowie w scenie typu „spotkanie” (obóz najemników, duch w kamiennym kręgu) atakują dopiero sprowokowani albo gdy MG uzna, że rozmowa poszła źle – inaczej drużyna odchodzi bez walki. Tylko sceny typu „walka” i finał ze strażnikiem przychodzą same.
- **Koniec gry:** porażka, gdy wszyscy gracze są nieprzytomni; zwycięstwo, gdy drużyna wykona cel finału (scenariusz bez celu w scenach: po rozstrzygnięciu wszystkich starć); połowiczny sukces, gdy drużyna przejdzie wszystkie sceny bez celu; w przeciwnym razie limit tur. Po zakończeniu (poza limitem) MG opowiada epilog. Sesja ze scenami trwa dłużej i robi więcej zapytań do modelu – zalecane `--turns 60`.
- **Scenariusz** (`data/scenarios/*.md`) określa miejsce, wstęp, cel, sceny (z tropami, wrogami, NPC i celem finału) i wskazówki dla GM. Wskazówki trafiają do `hidden_info` i do promptów GM, ale nie do stanu publicznego ani graczy.
- **Ograniczenia:** jakość narracji zależy od modelu; NPC rozmawiają, ale nie mają mechaniki (nie handlują przedmiotami, nie dołączają do walki), a NpcRAG nadal nie jest odpytywany w trakcie gry; wiadomości prywatne są obsługiwane przez `visible_to`, ale nikt ich nie wysyła.

### Raport sesji

Każda gra ma własny folder `outputs/sessions/<data>_<scenariusz>/`:

- `session.html` – czytelna kronika: wypowiedzi postaci jako dymki, narracja GM, rzuty kośćmi (trafienie / pudło, obrażenia), stan drużyny po każdej turze, ilustracje przy scenach, które przedstawiają. Przełączniki chowają mechanikę i stan, a kliknięcie powiększa obraz. W trakcie gry strona odświeża się co 20 s, a po grze otwiera się w przeglądarce.
- `session.pdf` – ten sam raport w formacie A4 do wydruku lub wysłania; zapisuje go Edge albo Chrome w trybie bez okna (inną przeglądarkę wskazuje zmienna `PDF_BROWSER`). Bez przeglądarki gra kończy się normalnie, a PDF jest pomijany z komunikatem,
- `events.jsonl` – te same zdarzenia w formie danych (typ, mówca, tura, tekst, rzuty), do analizy,
- `session.json` – metadane (scenariusz, modele, ziarno, wynik), `images/` – ilustracje z `index.jsonl`.

Spis wszystkich sesji: `outputs/sessions/index.html`. Ilustracje są osadzone w `session.html`, więc raport to jeden samodzielny plik (można go wysłać albo otworzyć w podglądzie pliku). Otwarcie w przeglądarce bez szukania ścieżki: `python -m src.session` (ostatnia sesja) albo `python -m src.session --all` (spis sesji). PDF dla zapisanych wcześniej gier: `python -m src.session --pdf` (ostatnia sesja) lub `--pdf --all` (wszystkie); raport jest przy tym odbudowywany z `events.jsonl` w aktualnym wyglądzie. Raport powstaje także po przerwaniu gry (Ctrl+C). W terminalu (biblioteka `rich`) każda postać ma własny kolor, rzuty są wyróżnione, a stan drużyny to tabela z paskami HP. Przy przekierowaniu wyjścia do pliku (np. transkrypty eksperymentów) wypisywany jest zwykły tekst.

**Przedmioty w użyciu.** Pod kartami drużyny raport ma moduł z małymi obrazkami przedmiotów, których użyto w sesji: broń z liczbą ataków i trafień, zużyte przedmioty (mikstury, prowiant, bandaże), przekazania i kto ich używał. Te same ikonki stoją przy liniach mechaniki („Lyra atakuje… (łuk)”, „Brom używa: mikstura leczenia…”) i przy ekwipunku na kartach postaci. Dane pochodzą z linii mechaniki (`src/session/items.py`). Ikony leżą we wspólnej bibliotece `assets/items/` (PNG 128 px + `index.json` z promptem i seedem) i powstają raz na przedmiot: po sesji z ilustracjami brakujące są dorabiane modelem DreamShaper (3 warianty, wybór przez CLIP; `src/image_gen/item_icons.py`). Polskie nazwy są tłumaczone na opis wyglądu słownikiem: pełne nazwy z ekwipunku startowego, rdzenie słów dla nowych przedmiotów od MG („mikstura siły” → fiolka), a nieznane jako mieszek podróżny. Przedmiot bez ikony ma w raporcie znak 🎒. Ikony bez grania i odświeżenie raportów zapisanych sesji: `python -m scripts.generate_item_icons [folder sesji ...]`. Wyłączenie: `IMAGE_ITEM_ICONS=false`.

Galeria z osadzonymi obrazami (`images/gallery.html`) nadal powstaje w folderze sesji. Odbudowa z istniejących obrazów: `python -c "from src.image_gen.gallery import Gallery; Gallery('outputs/sessions/<folder>/images').build_html()"`.

## Style rozgrywki (vibe)

Styl rozgrywki wybiera się opcją `--vibe`. Opis z `data/player_preferences/vibe_profiles.md` trafia do promptu GM, a styl ustawia też trudność startową i liczbę wrogów w starciu:

| Vibe | Opis | Trudność startowa | Wrogowie w starciu |
|------|------|-------------------|--------------------|
| `chaotyczna` | Częste losowe zdarzenia, nieprzewidywalne NPC | 1,0 | losowo 1–3 |
| `trudna` | Surowe konsekwencje, możliwa śmierć postaci | 1,5 | 2–3 |
| `spokojna` | Narracyjna, stopniowe rozkręcanie akcji | 0,7 | 1 |
| `zrównoważona` | Mix akcji i narracji (domyślna) | 1,0 | 1–2 |

## Dodawanie wiedzy

Umieść pliki `.txt` lub `.md` w odpowiednich folderach:
- `data/lore/` – historia i świat gry
- `data/npcs/` – opisy postaci NPC
- `data/rules/` – zasady gry dla Sędziego RAG
- `data/combat/` – zasady walki i bestiariusz dla CombatRAG (statystyki wrogów w kodzie są w `src/game_state/mechanics.py`)
- `data/scenarios/` – scenariusze (sekcje: `Miejsce`, `Wstęp`, `Cel`, `Sceny` (format w `scenario_template.md`), `Zakończenia`, `Wskazówki dla Mistrza Gry`; starsze `Spotkania` i `Postacie niezależne` nadal działają)
- `data/random_tables/` – tabele losowe, nagrody, imiona NPC

Indeksy ChromaDB budowane są od zera tylko wtedy, gdy zmieni się zawartość plików w folderze lub model embeddings (odcisk w `chroma_db/rag_fingerprints.json`), więc restart nie dubluje wpisów. Dziennik fabuły (`data/chronicle/journal.json`) zaczyna się pusty w każdej sesji (poprzedni trafia do `data/chronicle/archive/`; `--keep-journal` to wyłącza), jest uzupełniany podczas rozgrywki i kompresowany przez ChronicleRAG po przekroczeniu 40 wpisów; streszczenie (wymuszone po polsku, z jedną ponowną próbą, gdy model odpowie po angielsku) trafia do kontekstu graczy.

## Testy

```bash
pip install pytest
pytest tests
```

Testy jednostkowe (192) używają atrapy LLM i fałszywych embeddingów, więc nie wymagają Ollamy ani GPU: indeksowanie RAG i reranker, parser i stosowanie zmian stanu, mechanika walki (kości, ataki, PvP, przedmioty, tura wrogów, trudność), scenariusze i vibe, orkiestrator (cała sesja do zwycięstwa lub porażki, kompresja dziennika, kontekst graczy, osobne modele), `image_gen` (parser sceny, prompt, galeria, pipeline z atrapą generatora, nagłówek kompozycji, wybór wariantu) oraz skrypty (metryki transkryptu, podsumowanie eksperymentu, ocena ludzka, wykresy).

Testy na żywo (`tests/live`, 5 przypadków: RAG-i, polska narracja GM, decyzje gracza, klasyfikator akcji, krótka sesja) są domyślnie pomijane. Uruchomienie przy działającej Ollamie: `$env:RPG_LIVE_TESTS=1; pytest tests/live -q`.

## Generowanie ilustracji

### Jak to działa

1. Ilustrację wyzwala tylko narracja Mistrza Gry. `SceneDirector` (LLM) zamienia ją na opis sceny w JSON po angielsku (miejsce, postacie, akcja, nastrój, światło) i ocenia jego ważność w skali 1–5. Ilustrowany jest ostatni moment (wcześniejsze zdarzenia to tylko tło); reżyser zna ekwipunek postaci i wrogów obecnych w scenie, a błędne lub polskie nazwy wrogów w opisie akcji są poprawiane w kodzie („werewolf”, „wilk” → „wolf”).
2. Obraz powstaje, gdy ważność ≥ progu (`IMAGE_IMPORTANCE_THRESHOLD`, domyślnie 4); pierwsza scena jest ilustrowana zawsze, a łącznie nie więcej niż `IMAGE_MAX_IMAGES`. Obrazy są rozkładane równomiernie na zaplanowaną liczbę tur (`--turns`), a kilka (do 1/4 limitu) jest zarezerwowanych na pojawienie się wrogów – te sceny omijają odstęp i filtr ważności, więc finałowe starcie też ma ilustrację.
   Kod poprawia też płeć postaci („her sword” → „his dagger”) i broń zgodnie z ekwipunkiem. Miejsce akcji pilnuje sceneria scenariusza (sekcja `## Obraz miejsca`), więc w lesie nie pojawiają się zaułki ani korytarze, a pora dnia jest stała. Momenty, których model dyfuzyjny nie umie pokazać (podanie przedmiotu, rozmowa), dostają niską ważność. W walce w kadrze jest zawsze cała drużyna.
3. `PromptBuilder` zaczyna prompt od nagłówka kompozycji z liczbą postaci ze stanu gry („two human adventurers facing two goblins, wide shot”). Dalej idą karty postaci i wygląd wrogów ze wzmocnioną wagą (składnia `(tekst:1.2)`), miejsce, akcja, światło i nastrój, a na końcu stały blok stylu. Rany to krótkie „wounded” / „bloodied” / „lying unconscious”. Gdy prompt przekracza 75 tokenów CLIP, usuwane są całe fragmenty od najmniej ważnych (nastrój, światło, potem skracana akcja), a postacie, wrogowie i miejsce zostają. Negatywny prompt wyklucza konie, armie i tłumy, a dla wilka także wilkołaka.
4. **Układ kadru (GLIGEN, domyślnie).** `layout.py` daje każdej postaci własną ramkę: bohaterów z lewej, każdego żywego wroga osobno z prawej, a nieprzytomnego bohatera nisko przy ziemi. Każda ramka ma własny opis wyglądu. `ImageGenerator` rysuje scenę modelem GLIGEN (`StableDiffusionGLIGENPipeline`, SD 1.4 z ramkami), więc liczba postaci wynika z liczby ramek, a cechy jednej postaci (np. kaptur Arina) nie przechodzą na wrogów. Prompt opisuje wtedy całą scenę z tłem (`PromptBuilder.build_layout`). Bez GLIGEN (`IMAGE_LAYOUT=none` albo brak modelu) używany jest zwykły SD 1.5 z wagami fragmentów promptu. Przy wrogach w ludzkim kształcie (domyślnie szkielety, `IMAGE_INPAINT_KINDS`) GLIGEN przenosił wygląd jednych postaci na drugie: rysował cztery szkielety albo czterech zakapturzonych ludzi. Dlatego dla nich pierwszy przebieg rysuje scenę bez opisu wrogów, a drugi przemalowuje ramkę każdego wroga jego własnym opisem. Drugi przebieg używa UNetu wytrenowanego do inpaintingu (`stable-diffusion-v1-5/stable-diffusion-inpainting`, `IMAGE_INPAINT_MODEL_ID`; pobierany jest sam UNet, ok. 1,7 GB). Bez niego wraca do zwykłego UNetu SD 1.5. W teście na scenach ze szkieletami częściej pojawiały się szkielety, ale nadal nie w każdym wariancie. Dla goblinów, wilka i widma drugi przebieg zwykle zostawiał w ramce samo tło, dlatego obejmuje tylko szkielety.
5. **Wybór wariantu.** Generowanych jest `IMAGE_CANDIDATES` wariantów (domyślnie 3, różne seedy). Gdy żaden wariant nie przejdzie wszystkich sprawdzeń, dokładane są kolejne, do `IMAGE_MAX_CANDIDATES` (domyślnie 6). `DetectionPicker` (`selection.py`) ocenia każdy wariant na trzy sposoby:
   - sprawdza każdą ramkę układu osobno: CLIP ocenia wycinek i rozstrzyga, czy stoi w nim właściwa postać, inna postać, czy jest tam samo tło (bez leżącego, nieprzytomnego bohatera, którego CLIP rozpoznawał przypadkowo);
   - wykrywa napisy i znaki wodne detektorem OWLv2 (zapytanie „a watermark”, próg 0,12); taki wariant dostaje karę równą dwóm złym ramkom;
   - liczy detektorem OWLv2 bohaterów i każdy rodzaj wroga (z wagą 0,5, bo samo liczenie myliło się, np. uznawało poroże za szkielet).

   Zapisywany jest wariant z najmniejszą karą. Alternatywa (`IMAGE_PICKER=clip`) to ocena podobieństwa CLIP, która słabo rozróżnia liczbę postaci. Ramki i oceny wariantów trafiają do `index.jsonl` (`layout`, `selection`).
6. **Wygląd: wagi DreamShaper i doszlifowanie.** Czyste SD 1.4 w GLIGEN rysowało płaskie tło i postacie jak czarne sylwetki w szeregu. Dlatego wagi UNetu i VAE GLIGEN są zastępowane wagami dopracowanego checkpointu SD 1.5 (`Lykon/dreamshaper-8`, `IMAGE_GLIGEN_UNET`; warstwy ramek GLIGEN zostają, ok. 2 GB). Wybrany wariant jest potem doszlifowany (`IMAGE_REFINE`): powiększony 2× (do 1024 px) i przemalowany img2img z niską siłą pełnym promptem sceny (karty postaci, akcja, światło), a następnie każda ramka postaci osobno w większej skali: bohater z pełną kartą postaci, wróg mocniej (gobliny i troll wychodziły z GLIGEN jak ludzie). Liczba postaci zostaje z GLIGEN. Bohater, który w opisie tury coś robi („Theron blocks the troll's strike…”), stoi w kadrze najbliżej wrogów, na pierwszym planie, a jego ramka dostaje tę czynność (nazwy wrogów zamienione na „the enemy”, żeby w ramce bohatera nie powstał goblin). W porównaniu na 8 scenach z jednej sesji panorama 768×512 dorysowywała dodatkowych bohaterów w lukach między ramkami, a mocniejsze trzymanie ramek (β 0,8) psuło sceny z goblinami, więc zostały kwadrat 512 i β 0,6. Render jednej ilustracji trwa ok. 1–2 minuty.
   **Pozy (ControlNet OpenPose, `IMAGE_POSE`).** Czynność z opisu tury wybiera pozę (`src/image_gen/poses.py`: łuk, cios, zasłona, rzut, unik, czar, gotowość), a jej szkielet OpenPose jest rysowany w ramce postaci i steruje przemalowaniem całego obrazu (`lllyasviel/control_v11p_sd15_openpose`, ok. 0,7 GB) z wyższą siłą (0,65). W porównaniu na 8 scenach wyraźne pozy akcji (napięty łuk, uniesiony miecz) pojawiały się rzadko, bo układ z GLIGEN przeważa. Szkielet trzyma jednak sylwetki na miejscu, więc mocniejsze przemalowanie nie gubi postaci, a bohaterowie wychodzą zgodni z kartami (zamiast podobnych do siebie klonów), dlatego `refine` jest domyślne. Pozy w przebiegu na każdą postać (`detail`, `both`) zostawiały widoczne prostokątne łaty i są tylko opcją.
7. Ollama i model dyfuzyjny nie mieszczą się razem w 6 GB VRAM, dlatego przed renderowaniem model Ollama jest wyładowywany (`IMAGE_UNLOAD_OLLAMA`).

### Konfiguracja (`.env`)

| Zmienna | Domyślnie | Opis |
|---------|-----------|------|
| `IMAGE_GEN_MODE` | `off` | `off` / `inline` / `deferred` |
| `IMAGE_MODEL_ID` | `stable-diffusion-v1-5/stable-diffusion-v1-5` | model bazowy |
| `IMAGE_LORA_PATHS` | – | wagi LoRA rozdzielone średnikiem |
| `IMAGE_LORA_SCALE` | `0.8` | siła adaptera LoRA |
| `IMAGE_STEPS`, `IMAGE_GUIDANCE`, `IMAGE_SEED` | `25`, `7.0`, `42` | parametry generowania |
| `IMAGE_OUTPUT_DIR` | `./outputs/images` | katalog wyjściowy |
| `IMAGE_IMPORTANCE_THRESHOLD`, `IMAGE_MAX_IMAGES` | `4`, `20` | filtr ilustrowanych scen |
| `IMAGE_UNLOAD_OLLAMA` | `true` | zwalnianie VRAM przed renderowaniem |
| `IMAGE_CANDIDATES` | `3` | liczba wariantów sceny; zapisywany najlepszy (1 = bez wyboru) |
| `IMAGE_LAYOUT` | `gligen` | `gligen` (ramki postaci) / `none` (sam prompt, SD 1.5) |
| `IMAGE_GLIGEN_MODEL_ID`, `IMAGE_GLIGEN_BETA` | `masterful/gligen-1-4-generation-text-box`, `0.6` | model GLIGEN i ułamek kroków, w których pilnuje ramek |
| `IMAGE_PICKER` | `detector` | wybór wariantu: `detector` (ramki sprawdzane przez CLIP, napisy i liczba postaci przez OWLv2) / `clip` |
| `IMAGE_MAX_CANDIDATES` | `6` | górny limit wariantów, gdy liczba postaci się nie zgadza |
| `IMAGE_ENEMY_INPAINT`, `IMAGE_INPAINT_KINDS`, `IMAGE_INPAINT_STRENGTH`, `IMAGE_INPAINT_MODEL_ID` | `true`, `szkielet`, `1.0`, `stable-diffusion-v1-5/stable-diffusion-inpainting` | drugi przebieg: przemalowanie ramek wrogów podanych rodzajów |
| `IMAGE_GLIGEN_UNET` | `Lykon/dreamshaper-8` | checkpoint, którego wagi UNetu i VAE zastępują SD 1.4 w GLIGEN (pusty = czyste SD 1.4) |
| `IMAGE_REFINE`, `IMAGE_REFINE_MODEL_ID` | `true`, `Lykon/dreamshaper-8` | doszlifowanie wybranego wariantu i jego model img2img |
| `IMAGE_REFINE_SCALE`, `IMAGE_REFINE_STRENGTH` | `2.0`, `0.45` | powiększenie i siła przemalowania całego obrazu |
| `IMAGE_DETAIL_STRENGTH`, `IMAGE_ENEMY_DETAIL_STRENGTH`, `IMAGE_DETAIL_SIZE` | `0.5`, `0.6`, `768` | przebieg na każdą postać: siła dla bohaterów i wrogów, dłuższy bok wycinka |
| `IMAGE_WIDTH`, `IMAGE_HEIGHT` | `512`, `512` | rozmiar pierwszego przebiegu (przed powiększeniem); szerszy kadr (640, 768, 896 × 512) GLIGEN wypełnia dodatkowymi postaciami, więc zostaje kwadrat |
| `IMAGE_POSE`, `IMAGE_POSE_STRENGTH`, `IMAGE_POSE_DETAIL_STRENGTH`, `IMAGE_POSE_SCALE`, `IMAGE_CONTROLNET_ID` | `refine`, `0.65`, `0.65`, `1.0`, `lllyasviel/control_v11p_sd15_openpose` | pozy z opisu tury: `off` / `refine` / `detail` / `both` |
| `IMAGE_ITEM_ICONS`, `IMAGE_ITEM_ICON_DIR`, `IMAGE_ICON_MODEL_ID` | `true`, `assets/items`, `Lykon/dreamshaper-8` | ikonki przedmiotów do raportu sesji |

Ilustracje zapisanej sesji można wygenerować ponownie obecnym torem i porównać ze starymi (te same narracje, stan gry i seed pierwszego wariantu): `python -m scripts.rerender_session outputs/sessions/<sesja> [--layout gligen|none] [--picker detector|clip] [--out nazwa] [--baseline inny_przebieg] [--turns 20,23]`. Wynik trafia do `<sesja>/<nazwa>/compare.html`. Modele GLIGEN (fp16, ok. 2,6 GB) i OWLv2 (ok. 620 MB) pobierają się z Hugging Face przy pierwszym użyciu.

### Trening LoRA stylu

Przygotowanie zbioru (obrazy w `raw/style`; panoramy są dzielone na kwadratowe wycinki, podział train/val bez wycieku między wycinkami jednego obrazu):

```bash
python -m scripts.prepare_dataset --src raw/style --dst data/training/style --trigger rpgstyle --caption_rules data/training/caption_rules.json
```

Trening (domyślnie rank 16, 1000 kroków, batch 2 × akumulacja 2, ok. 1,2–2 s/krok na RTX 4050):

```bash
python -m scripts.train_lora --data_dir data/training/style --output_dir outputs/lora/style_r16
```

Co `--eval_every` kroków liczone są `val_loss` i CLIP Score na obrazach walidacyjnych. Wagi zapisują się do `best/` (najniższy `val_loss`) i `final/`; logi do `train_log.csv` i `eval_log.csv`. W przebiegu referencyjnym `val_loss` spadł z 0,1282 do 0,1247, a CLIP Score walidacyjny wzrósł z 32,1 do ok. 33.

### Eksperyment porównawczy

```bash
python -m scripts.run_experiments --out outputs/experiments/main
```

Porównuje (te same sceny i seedy, więc różnice są sparowane):

- **model opisujący scenę:** `llama3`, `qwen2.5:7b`, `mistral` oraz baseline `naive` (surowy polski tekst, bez LLM),
- **kontekst:** lore z RAG i karty postaci vs sam opis zdarzeń,
- **wariant obrazu:** SD 1.5 vs SD 1.5 + LoRA.

Metryki: CLIP Score względem niezależnego opisu referencyjnego, wierność stylu (podobieństwo CLIP do zbioru treningowego), spójność postaci (DINOv2-I, CLIP-I) oraz jakość specyfikacji sceny (poprawność JSON, zgodność postaci, opóźnienie). Różnice mają 95% przedziały ufności z bootstrapu po scenach. Fazy (`--phase specs|render|eval|all`) są wznawialne. Wyniki trafiają do `summary.md`, `summary.json`, `results.csv`, `consistency.csv` oraz siatek porównawczych `comparison_*.png`.

Wyniki przebiegu referencyjnego (12 scen × 3 seedy, 504 obrazy):

| Wniosek | Wynik |
|---------|-------|
| Opis sceny od LLM vs surowy tekst | CLIP Score wyższy o ok. 5,6–6,2 pkt (istotne) |
| LoRA vs base: wierność stylu | +0,016 [+0,008, +0,025] (istotne) |
| LoRA vs base: CLIP Score | −0,49 [−1,02, +0,03] (nieistotne; spadek istotny tylko dla `qwen2.5:7b`) |
| Kontekst vs brak: spójność postaci (DINOv2-I) | +0,21 [+0,12, +0,28] (istotne) |
| Kontekst vs brak: CLIP Score | brak istotnej różnicy |
| `llama3` vs `qwen2.5:7b` | brak istotnej różnicy; `mistral` ok. 1 pkt wyżej, ale najgorzej wskazuje postacie na scenie |

Ograniczenia przebiegu referencyjnego: tylko 12 scen (zbiór ma już 24, ale przebieg nie został powtórzony); przedziały dla spójności są zbyt wąskie (jednostką jest para postać–seed, a nie niezależna scena); kontekst łączył lore i karty postaci, więc nie rozdzielał ich wpływu; SD 1.5 słabo radzi sobie ze scenami z wieloma postaciami.

Powtórzenie na 24 scenach z rozdzieleniem lore i kart postaci (fazy są wznawialne, więc liczone są tylko brakujące wyniki):

```bash
python -m scripts.run_experiments --out outputs/experiments/main --context-levels ctx noctx lore cards
```

`lore` to sam kontekst z RAG, `cards` to same karty postaci, a `ctx` to oba naraz. Do `summary.md` trafiają dodatkowe porównania: `lore vs noctx`, `cards vs noctx`, `ctx vs lore`, `ctx vs cards`.

### Ocena ludzka i wykresy

```bash
python -m scripts.human_eval build --exp outputs/experiments/main --pairs 30
python -m scripts.human_eval analyze --answers human_eval_answers.json
python -m scripts.plot_results
```

`build` tworzy ankietę HTML z parami LoRA vs base w losowej kolejności (kryteria: zgodność z opisem i estetyka), a `analyze` liczy odsetek wygranych LoRA z przedziałem Wilsona i testem znaków. `plot_results` zapisuje do `outputs/figures/` krzywe treningu LoRA, wyniki eksperymentu i (jeśli istnieje) porównanie modeli w grze.

## Porównanie modeli w rolach GM i gracz

```bash
python -m scripts.run_game_experiments --out outputs/game_experiments/main --games 5
```

Domyślne warunki (`gm/player`): `llama3/llama3` (bazowy), `qwen2.5:7b/llama3`, `mistral/llama3`, `llama3/qwen2.5:7b`, `llama3/mistral`, czyli osobno zmienia się rola GM i rola gracza. Każdy warunek to N gier z tymi samymi ziarnami kości; gry mają własny dziennik (nie ruszają `data/chronicle`) i są wznawialne. Metryki: ukończenie i wynik gry, postęp (rozpoczęte i wygrane starcia, pokonani wrogowie), zgodność narracji z rzutami z kodu, błędy JSON klasyfikatora i arbitra, próby ataku na sojuszników i użycia nieposiadanych przedmiotów, angielskie słowa i powtórzenia, czasy odpowiedzi. Różnice względem warunku bazowego mają 95% przedziały ufności z bootstrapu sparowanego po ziarnie. Wyniki: `summary.md`, `summary.json`, `results.csv` i transkrypty gier. LLM nie jest ziarnowany, więc do wniosków trzeba kilkunastu gier na warunek.
