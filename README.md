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
│   ├── scenario.py           ← wczytywanie scenariuszy i profili vibe z data/
│   └── state_updater.py      ← parser odpowiedzi arbitra, stosowanie zmian HP/ekwipunku, filtr narracji
├── session/
│   ├── log.py                ← SessionLog: jedno wejście dla zdarzeń (terminal + zapis)
│   ├── console.py            ← kolorowy terminal (rich) albo zwykły tekst przy przekierowaniu do pliku
│   ├── recorder.py           ← folder sesji: events.jsonl, session.json, session.html, spis sesji
│   └── report.py             ← raport HTML sesji i strona ze spisem sesji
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
├── npcs/               ← opisy postaci NPC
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
| `--players 1-2` | liczba graczy AI (Arin, Theron) |
| `--seed N` | ziarno rzutów kośćmi (powtarzalna mechanika; modele LLM nie są ziarnowane) |
| `--debug-hang S` | po zakończeniu gry zrzuca stosy wątków, jeśli proces nie wyjdzie w S sekund |
| `--no-open` | nie otwieraj raportu sesji w przeglądarce po grze (domyślnie raport się otwiera) |
| `--no-pdf` | nie zapisuj raportu do PDF (domyślnie `session.pdf` powstaje obok `session.html`) |
| `--plain` | zwykły tekst w terminalu zamiast kolorowych paneli |

Przykład z różnymi modelami: `python main.py --gm-model qwen2.5:7b --player-model llama3 mistral`. Ollama sama wymienia modele w pamięci GPU, więc przy 6 GB VRAM każda zmiana modelu w trakcie tury chwilę trwa.

### Przebieg rozgrywki

- **Rozmowa swobodna (jak przy stole):** każdy gracz odpowiada w trzech liniach: `MÓWIĘ:` (co postać mówi do drużyny), `ROBIĘ:` (jedna czynność albo `-`) i `PYTAM MG:` (pytanie o świat albo `-`). Parser toleruje markdown, brak polskich znaków i etykiety w środku linii, a bez etykiet cały tekst jest wypowiedzią. Czynności niepewne (badanie, nasłuchiwanie, skradanie, wspinaczka…) rozstrzyga test k20 vs DC 12 w kodzie. Po każdej rundzie **Mistrz Gry odpowiada drużynie**: odpowiada na pytania, opisuje skutki czynności zgodnie z wynikiem testu i dodaje nowy szczegół, który popycha historię. Zna nadchodzące zagrożenie ze scenariusza, więc może je zapowiadać. Kończy linią `DALEJ: ROZMOWA` albo `DALEJ: STARCIE`; starcie zaczyna się najwcześniej po 2 odpowiedziach GM, a po 3 zagrożenie nadchodzi samo. Wrogów wprowadza system, a GM opisuje ich pojawienie się pod dokładnie tymi nazwami.
- **Drużyna:** każdy gracz wie, kto jest w drużynie i że sobie ufacie, a w starciu widzi „walczysz ramię w ramię z …” (cechy w rodzaju „nie ufa obcym” nie dotyczą towarzysza).
- **Starcie (tryb turowy):** gracz kończy odpowiedź linią `AKCJA: ...`, a GM-LLM klasyfikuje tylko tę deklarację (atak, obrona, przedmiot, ucieczka, sprawdzenie). **Kod rozstrzyga akcję**: rzut k20 + bonus vs AC, obrażenia zależne od broni z ekwipunku, tura wrogów, leczenie miksturą. Atak na sojusznika jest odrzucany, użycie przedmiotu, którego gracz nie ma, nie działa. Mikstura przy pełnym HP nie jest zużywana. GM dostaje wynik jako wiążący fakt razem z podsumowaniem w jednym zdaniu („AKCJA UDANA – cios trafił…”) i tylko go opisuje (prompty zabraniają mu i graczom podawania własnych wyników rzutów); w konsoli widać linie `[Mechanika]`. Starcie trwa do pokonania wrogów (maks. 8 rund, potem wrogowie się wycofują), po czym trudność jest korygowana (0,5–2,0) zależnie od kondycji graczy.
- **Stan:** HP, ekwipunek i `active` zmienia kod. W starciu HP zmienia wyłącznie mechanika, a arbiter (drugie wywołanie LLM) ustala tylko zdobyte i utracone przedmioty. Poza starciem arbiter może jeszcze zmienić HP (np. pułapka).
- **Koniec gry:** porażka, gdy wszyscy gracze są nieprzytomni; zwycięstwo po rozstrzygnięciu wszystkich starć scenariusza; w przeciwnym razie limit tur.
- **Scenariusz** (`data/scenarios/*.md`) określa miejsce, wstęp, cel, listę starć i wskazówki dla GM. Wskazówki trafiają do `hidden_info` i do promptów GM, ale nie do stanu publicznego ani graczy.
- **Ograniczenia:** jakość narracji zależy od modelu; NPC to na razie wrogowie z systemu walki (brak sojuszniczych NPC z dialogami); wiadomości prywatne są obsługiwane przez `visible_to`, ale nikt ich nie wysyła.

### Raport sesji

Każda gra ma własny folder `outputs/sessions/<data>_<scenariusz>/`:

- `session.html` – czytelna kronika: wypowiedzi postaci jako dymki, narracja GM, rzuty kośćmi (trafienie / pudło, obrażenia), stan drużyny po każdej turze, ilustracje przy scenach, które przedstawiają. Przełączniki chowają mechanikę i stan, a kliknięcie powiększa obraz. W trakcie gry strona odświeża się co 20 s, a po grze otwiera się w przeglądarce.
- `session.pdf` – ten sam raport w formacie A4 do wydruku lub wysłania; zapisuje go Edge albo Chrome w trybie bez okna (inną przeglądarkę wskazuje zmienna `PDF_BROWSER`). Bez przeglądarki gra kończy się normalnie, a PDF jest pomijany z komunikatem,
- `events.jsonl` – te same zdarzenia w formie danych (typ, mówca, tura, tekst, rzuty), do analizy,
- `session.json` – metadane (scenariusz, modele, ziarno, wynik), `images/` – ilustracje z `index.jsonl`.

Spis wszystkich sesji: `outputs/sessions/index.html`. Ilustracje są osadzone w `session.html`, więc raport to jeden samodzielny plik (można go wysłać albo otworzyć w podglądzie pliku). Otwarcie w przeglądarce bez szukania ścieżki: `python -m src.session` (ostatnia sesja) albo `python -m src.session --all` (spis sesji). PDF dla zapisanych wcześniej gier: `python -m src.session --pdf` (ostatnia sesja) lub `--pdf --all` (wszystkie); raport jest przy tym odbudowywany z `events.jsonl` w aktualnym wyglądzie. Raport powstaje także po przerwaniu gry (Ctrl+C). W terminalu (biblioteka `rich`) każda postać ma własny kolor, rzuty są wyróżnione, a stan drużyny to tabela z paskami HP. Przy przekierowaniu wyjścia do pliku (np. transkrypty eksperymentów) wypisywany jest zwykły tekst.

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
- `data/scenarios/` – scenariusze (sekcje: `Miejsce`, `Wstęp`, `Cel`, `Spotkania` jako lista `- goblin x2`, `Zakończenia`, `Wskazówki dla Mistrza Gry`)
- `data/random_tables/` – tabele losowe, nagrody, imiona NPC

Indeksy ChromaDB budowane są od zera tylko wtedy, gdy zmieni się zawartość plików w folderze lub model embeddings (odcisk w `chroma_db/rag_fingerprints.json`), więc restart nie dubluje wpisów. Dziennik fabuły (`data/chronicle/journal.json`) zaczyna się pusty w każdej sesji (poprzedni trafia do `data/chronicle/archive/`; `--keep-journal` to wyłącza), jest uzupełniany podczas rozgrywki i kompresowany przez ChronicleRAG po przekroczeniu 40 wpisów; streszczenie (wymuszone po polsku, z jedną ponowną próbą, gdy model odpowie po angielsku) trafia do kontekstu graczy.

## Testy

```bash
pip install pytest
pytest tests
```

Testy jednostkowe (90) używają atrapy LLM i fałszywych embeddingów, więc nie wymagają Ollamy ani GPU: indeksowanie RAG i reranker, parser i stosowanie zmian stanu, mechanika walki (kości, ataki, PvP, przedmioty, tura wrogów, trudność), scenariusze i vibe, orkiestrator (cała sesja do zwycięstwa lub porażki, kompresja dziennika, kontekst graczy, osobne modele), `image_gen` (parser sceny, prompt, galeria, pipeline z atrapą generatora) oraz skrypty (metryki transkryptu, podsumowanie eksperymentu, ocena ludzka, wykresy).

Testy na żywo (`tests/live`, 5 przypadków: RAG-i, polska narracja GM, decyzje gracza, klasyfikator akcji, krótka sesja) są domyślnie pomijane. Uruchomienie przy działającej Ollamie: `$env:RPG_LIVE_TESTS=1; pytest tests/live -q`.

## Generowanie ilustracji

### Jak to działa

1. Ilustrację wyzwala tylko narracja Mistrza Gry. `SceneDirector` (LLM) zamienia polskie zdarzenia na opis sceny w JSON po angielsku (miejsce, postacie, akcja, nastrój, światło) i ocenia jego ważność w skali 1–5.
2. Obraz powstaje, gdy ważność ≥ progu (`IMAGE_IMPORTANCE_THRESHOLD`, domyślnie 4); pierwsza scena jest ilustrowana zawsze, a łącznie nie więcej niż `IMAGE_MAX_IMAGES`.
3. `PromptBuilder` składa prompt z opisu sceny, kart postaci (stałe opisy wyglądu Arina i Therona, modyfikatory z HP, np. „wounded") i stałego bloku stylu. Ucinany jest tylko opis sceny, więc styl zawsze mieści się w limicie CLIP.
4. `ImageGenerator` generuje obraz (SD 1.5, 512×512, ten sam seed i prompt dają ten sam wynik).
5. Ollama i model dyfuzyjny nie mieszczą się razem w 6 GB VRAM, dlatego przed renderowaniem model Ollama jest wyładowywany (`IMAGE_UNLOAD_OLLAMA`).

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
