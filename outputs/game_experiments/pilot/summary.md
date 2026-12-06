# Porównanie modeli w rolach GM i gracza

Warunek bazowy: `llama3/llama3` (format `gm/player`). Średnia z gier i 95% CI (bootstrap).

| Warunek | gry | ukończone gry | zwycięstwo | porażka | liczba tur | narracja przeczy rzutom | błędy JSON klasyfikatora akcji (na akcję) | błędy JSON arbitra (na akcję) | zrzuty stanu w narracji GM (na wiadomość) | ataki na sojuszników (na akcję) | użycie nieposiadanych przedmiotów (na akcję) | angielskie słowa w narracji GM | angielskie słowa u graczy | powtórzone zdania | zmyślone rzuty w narracji GM | zmyślone rzuty u graczy | średni czas odpowiedzi GM [s] | czas gry [min] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| llama3/llama3 | 2 | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 8.000 [8.000, 8.000] | 0.143 [0.000, 0.286] | 0.000 [0.000, 0.000] | 0.146 [0.125, 0.167] | 0.056 [0.000, 0.111] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.010 [0.000, 0.021] | 0.100 [0.066, 0.133] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 7.065 [6.558, 7.573] | 9.457 [9.110, 9.803] |
| qwen2.5:7b/llama3 | 2 | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 8.000 [8.000, 8.000] | 0.071 [0.000, 0.143] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.114 [0.066, 0.162] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 9.905 [9.595, 10.215] | 16.329 [15.679, 16.980] |

## Różnice względem warunku bazowego (sparowane po ziarnie kości)

| Warunek | metryka | pary | różnica [95% CI] | istotne | lepiej? |
|---|---|---|---|---|---|
| qwen2.5:7b/llama3 | ukończone gry | 2 | +0.000 [+0.000, +0.000] | nie | - |
| qwen2.5:7b/llama3 | zwycięstwo | 2 | +0.000 [+0.000, +0.000] | nie | - |
| qwen2.5:7b/llama3 | porażka | 2 | +0.000 [+0.000, +0.000] | nie | - |
| qwen2.5:7b/llama3 | liczba tur | 2 | +0.000 [+0.000, +0.000] | nie | - |
| qwen2.5:7b/llama3 | narracja przeczy rzutom | 2 | -0.071 [-0.286, +0.143] | nie | - |
| qwen2.5:7b/llama3 | błędy JSON klasyfikatora akcji (na akcję) | 2 | +0.000 [+0.000, +0.000] | nie | - |
| qwen2.5:7b/llama3 | błędy JSON arbitra (na akcję) | 2 | -0.146 [-0.167, -0.125] | tak | tak |
| qwen2.5:7b/llama3 | zrzuty stanu w narracji GM (na wiadomość) | 2 | -0.056 [-0.111, +0.000] | nie | - |
| qwen2.5:7b/llama3 | ataki na sojuszników (na akcję) | 2 | +0.000 [+0.000, +0.000] | nie | - |
| qwen2.5:7b/llama3 | użycie nieposiadanych przedmiotów (na akcję) | 2 | +0.000 [+0.000, +0.000] | nie | - |
| qwen2.5:7b/llama3 | angielskie słowa w narracji GM | 2 | +0.000 [+0.000, +0.000] | nie | - |
| qwen2.5:7b/llama3 | angielskie słowa u graczy | 2 | -0.010 [-0.021, +0.000] | nie | - |
| qwen2.5:7b/llama3 | powtórzone zdania | 2 | +0.015 [-0.067, +0.096] | nie | - |
| qwen2.5:7b/llama3 | zmyślone rzuty w narracji GM | 2 | +0.000 [+0.000, +0.000] | nie | - |
| qwen2.5:7b/llama3 | zmyślone rzuty u graczy | 2 | +0.000 [+0.000, +0.000] | nie | - |
| qwen2.5:7b/llama3 | średni czas odpowiedzi GM [s] | 2 | +2.840 [+2.023, +3.657] | tak | nie |
| qwen2.5:7b/llama3 | czas gry [min] | 2 | +6.872 [+6.568, +7.176] | tak | nie |

Uwaga: LLM nie jest ziarnowany, więc parowanie po ziarnie kości redukuje tylko część szumu; wnioski wymagają kilkunastu gier na warunek.
