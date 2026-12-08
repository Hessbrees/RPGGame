# Wygenerowane sesje a prawdziwe sesje RPG

Data: 8.12.2026

Porównanie tego, jak mówią gracze AI w naszych sesjach, z tym, jak mówią ludzie przy prawdziwym stole.
Z tej analizy wynikają zmiany w personach, promptach graczy i NPC (sekcja „Co zmieniono”).

## Źródła

| Źródło | Co to jest | Co z niego wzięto |
|---|---|---|
| **Nasze sesje** (`outputs/sessions/*/events.jsonl`, 6-8 grudnia) | 290 wypowiedzi w rozmowie swobodnej, 465 akcji w walce, 823 narracje GM; qwen2.5:7b, 2 graczy | długość wypowiedzi, ton (liczone skryptem) |
| **CRD3** – transkrypty Critical Role ([Rameshkumar i Bailey, ACL 2020](https://aclanthology.org/2020.acl-main.459); kopia [garrykuwanto/crd3-raw-dialogues](https://huggingface.co/datasets/garrykuwanto/crd3-raw-dialogues)) | zapis rozmów przy stole D&D, 159 odcinków | 8 odcinków (C1E002, C1E003, C1E102, C1E104, C1E106, C1E107, C2E016, C2E017): 12 961 wypowiedzi graczy i 4 878 wypowiedzi MG; bez duplikatów i bez pierwszych 60 linii (ogłoszenia sponsorów) |
| **FIREBALL** ([Zhu i in., ACL 2023](https://aclanthology.org/2023.acl-long.229)) | ok. 25 tys. sesji D&D prowadzonych na Discordzie (play-by-post) | obserwacje jakościowe o sposobie opisywania akcji |

Zastrzeżenia: CRD3 to nagrania po angielsku, a gracze to zawodowi aktorzy głosowi, więc raczej mówią więcej niż przeciętny stół.
W nagraniu jedna wypowiedź to fragment do zmiany mówcy, a u nas jedna tura gracza. Mimo to różnica jest kilkukrotna, więc kierunek zmian jest jasny.

## Długość wypowiedzi

| | mediana słów | średnia | 90. percentyl | ≤ 5 słów |
|---|---|---|---|---|
| Gracze – CRD3 | **6** | 8,4 | 17 | **46%** |
| MG – CRD3 | 11 | 24,2 | 60 | 26% |
| Nasi gracze – wypowiedź (`MÓWIĘ`) | **22,5** | 23,5 | 35 | 3% |
| Nasi gracze – czynność (`ROBIĘ`) | 12 | 12,3 | 18 | 6% |
| Nasi gracze – akcja w walce (bez linii `AKCJA:`) | **32** | 32,8 | 47 | 4% |
| Nasz MG – narracja | 66 | 69,8 | 102 | 0% |

Prawie połowa wypowiedzi prawdziwych graczy to krótkie wtrącenia: okrzyk, żart, odpowiedź jednym słowem.
82% ma najwyżej 12 słów. Nasz gracz w każdej turze mówił 1-2 pełne zdania, dopisywał czynność i pytanie do MG,
więc jedna tura miała łącznie ok. 45 słów. W walce gracze AI pisali akapit wewnętrznego monologu
(„Wpatruję się w Goblina, nie pozwalając sobie na lęk. Nadeszła pora…”) zamiast deklaracji.
FIREBALL opisuje to samo z drugiej strony: ludzie przy stole szczegółowo opisują tylko kluczowe momenty walki
(np. zabicie wroga), a resztę zgłaszają krótko.

## Ton i charakter

Policzone na 290 wypowiedziach naszych graczy z rozmowy swobodnej:

| Cecha | Udział |
|---|---|
| zaczyna się od imienia towarzysza („Theron, …”) | **87%** |
| zawiera pytanie do MG | **96%** (u ludzi w CRD3 pytajnikiem kończy się 22% wypowiedzi) |
| zawiera „ostrożni”/„uważaj” | 14% |
| przytakiwanie i podziękowania („masz rację”, „mówisz prawdę”, „dziękuję”) | 7% |
| przekleństwo, groźba, kpina | **0%** |

Gracze byli uprzejmi wobec siebie i zawsze zgodni („Arin, twoje obawy są słuszne”).
Nikt nie zażartował, nie przeklął, nie pokłócił się ani nie zagroził wrogowi. Częściowo wymuszał to sam prompt:
wymagał zwracania się do towarzysza po imieniu i zadawania pytania do MG w każdej turze.
Persony też były miękkie: „odważny, honorowy, lojalny”, „spokojny, uparty, opiekuńczy”.

NPC praktycznie nie istnieli. Profile z `data/npcs/npcs.md`, `NpcRAG` i `GameMasterAgent.play_npc()`
nie były używane w pętli gry, a `active_npcs` zawierało wyłącznie wrogów z systemu walki.

## Co zmieniono

1. **Persony z charakterem** (`src/game_state/party.py`). Każda postać ma ostre cechy, sposób mówienia, wadę,
   przykładową kwestię i gadatliwość:
   - Arin: cyniczny, chciwy, kąśliwy, klnie pod nosem;
   - Theron: porywczy, rozkazujący, bezwzględny wobec wrogów;
   - Lyra: zimna, małomówna, mówi pojedynczymi słowami;
   - Brom: zrzędliwy kapłan, fanatyczny wobec nieumarłych.
2. **Prompt gracza** (`src/agents/player_agent.py`). Gracz gra „jak doświadczony gracz przy stole”:
   - może kpić, kląć, sprzeczać się z drużyną i grozić wrogom; nie przytakuje odruchowo;
   - nie musi zaczynać od imienia towarzysza i pyta MG tylko wtedy, gdy czegoś nie wie;
   - zakaz szkodzenia towarzyszom zostaje.
3. **Długość wypowiedzi losowana na turę.** Do wyboru są: krótki komentarz (≤ 8 słów), jedno zdanie (≤ 16)
   albo 1-2 zdania (≤ 30). Wagi zależą od gadatliwości:
   - małomówny: 70/25/5;
   - zwięzły: 50/35/15;
   - gadatliwy: 30/45/25.

   Kod przycina odpowiedź do pełnych zdań (`clip_words`), bo małe modele nie trzymają się limitów z promptu.
   W walce opis akcji ma najwyżej 20 słów plus linię `AKCJA:`, a prompt prosi o okrzyk, groźbę albo zimną uwagę
   zamiast opisu uczuć.
4. **Krótsza narracja MG.** W walce 2-3 zdania (było 3-5), w rozmowie 2-4 (było 3-5).
   Postać, którą MG improwizuje, ma mieć własny interes.
5. **Napotykani NPC** (`src/game_state/npcs.py`, `data/npcs/npcs.md`, sekcja scenariusza `## Postacie niezależne`):
   - Las Szeptów: po 1. starciu zgryźliwa zielarka Maru, po 3. tchórzliwy goblin dezerter Hask;
   - Ruiny Elderath: na początku zbieraczka kości Ilsa, po 1. starciu przywódca bandytów Grisk.

   NPC zaczepia drużynę i odpowiada jej własnym głosem po każdej rundzie, a odchodzi po 2 odpowiedziach albo przed walką.
   Model grający NPC dostaje cały profil postaci: usposobienie, charakter, sposób mówienia, czego chce, co wie i sekret.
   Wiedzę zdradza tylko za coś w zamian albo po udanym teście drużyny, a sekretu nie zdradza nigdy.
6. **Metryki** (`transcript_metrics`):
   - `player_words_median` i `player_short_share` (udział wypowiedzi ≤ 6 słów) liczą tylko słowa mówione,
     bez czynności, pytania do MG i deklaracji;
   - `npc_messages` liczy wypowiedzi NPC.

   Dzięki temu w eksperymentach można porównać zwięzłość wypowiedzi z CRD3.

7. **Filtry na odpowiedziach modeli** (dodane po sesjach kontrolnych, bo same prompty nie wystarczyły):
   - narracja MG jest przycinana do pełnych zdań: 60 słów w walce, 90 w rozmowie;
   - z narracji MG w rozmowie usuwane są cytaty z bieżącej rundy (`drop_table_echo`) i kwestie, które MG
     dopisuje bohaterom lub NPC (`drop_lines_for`);
   - pytanie do MG jest dozwolone w pierwszej turze, a potem z szansą 35%: z linią `PYTAM MG` w szablonie
     model pytał w każdej turze;
   - gracz, który powtarza swoją zaczepkę z walki, i NPC, który powtarza siebie albo kwestię gracza,
     dostają jedną ponowną próbę;
   - z wypowiedzi znikają resztki szablonu: własne imię jako etykieta, `AKCJA:` w rozmowie, `->`.

## Po zmianach

Trzy krótkie sesje kontrolne na qwen2.5:7b, 2 graczy, ziarno 7, bez ilustracji:

- Ruiny Elderath, 7 tur;
- Las Szeptów, 12 tur (dwie sesje).

W każdej sesji drużyna spotkała jedną postać niezależną (Ilsę albo Maru). Kolejni NPC pojawiają się
po dalszych starciach, a limit tur kończył sesję wcześniej. Liczby są ze wszystkich trzech sesji łącznie,
więc obejmują wcześniejsze wersje filtrów. Próba jest mała (30 tur rozmowy, 41 akcji w walce):
to sprawdzenie kierunku, a nie pomiar.

| | przed | po | CRD3 (ludzie) |
|---|---|---|---|
| wypowiedź gracza – mediana słów | 22,5 | **8** | 6 |
| wypowiedź gracza – udział ≤ 5 słów | 3% | **30%** | 46% |
| akcja w walce – mediana słów (bez `AKCJA:`) | 32 | **16** | – |
| narracja MG – mediana słów | 66 | **53** | 11 (średnia 24) |
| zaczyna od imienia towarzysza | 87% | **3%** | – |
| przytakiwanie i podziękowania | 7% | **0%** | – |
| pytanie do MG w turze | 96% | 73% (ostatnia sesja: 67%) | 22% |
| wypowiedź NPC – mediana słów | – | 24 | – |

Przykłady z sesji kontrolnych (bez poprawek językowych):

- Arin: „Tysiąc diabłów, co za noc.” Theron: „Najpierw rąbię, potem pytam.”
- Theron do Arina w walce: „Idź do diabła, Arine. Za mną.”
- Maru wita drużynę: „Kolejni z żelazem w łapach. Las już was słyszy, głupcy. Czego?”, a potem żąda złota.
- Ilsa: „Chcete to wiedzieć? No cóż, to nie będzie darmowe.”

**Co się poprawiło:** gracze mówią krótko i mają charakter: kpią, przeklinają i sprzeczają się,
a Theron wydaje rozkazy. Nikt już nie przytakuje odruchowo. NPC mają własny głos i własne interesy.

**Co zostaje do zrobienia:**
- narracja MG jest nadal ok. 2 razy dłuższa niż u ludzkiego MG;
- MG czasem podaje liczby obrażeń, choć prompt tego zabrania (problem sprzed zmian);
- gracze czasem piszą o sobie w trzeciej osobie albo przejmują zaczepkę towarzysza z tej samej rundy;
- odsetek pytań do MG jest wyższy niż oczekiwane 35%, bo w małej próbie wypadły pechowe losowania
  (sprawdzone: wynik zgadza się z ziarnem);
- jakość polszczyzny ogranicza model 7B (np. „żelaznym głupcu”, „szeptych”).

Ostateczną ocenę dadzą nowe metryki (`player_words_median`, `player_short_share`, `npc_messages`)
w pełnym eksperymencie `scripts/run_game_experiments.py`.
