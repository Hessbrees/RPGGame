# Porównanie modeli w rolach GM i gracza

Warunek bazowy: `llama3/llama3` (format `gm/player`). Średnia z gier i 95% CI (bootstrap).

| Warunek | gry | ukończone gry | zwycięstwo | porażka | liczba tur | rozpoczęte starcia | wygrane starcia | pokonani wrogowie | narracja przeczy rzutom | błędy JSON klasyfikatora akcji (na akcję) | błędy JSON arbitra (na akcję) | zrzuty stanu w narracji GM (na wiadomość) | ataki na sojuszników (na akcję) | użycie nieposiadanych przedmiotów (na akcję) | angielskie słowa w narracji GM | angielskie słowa u graczy | powtórzone zdania | zmyślone rzuty w narracji GM | zmyślone rzuty u graczy | średni czas odpowiedzi GM [s] | czas gry [min] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| llama3/llama3 | 5 | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 12.000 [12.000, 12.000] | 2.000 [2.000, 2.000] | 0.200 [0.000, 0.600] | 1.000 [0.400, 1.600] | 0.114 [0.000, 0.229] | 0.000 [0.000, 0.000] | 0.305 [0.184, 0.415] | 0.008 [0.000, 0.024] | 0.000 [0.000, 0.000] | 0.013 [0.000, 0.037] | 0.000 [0.000, 0.001] | 0.000 [0.000, 0.000] | 0.084 [0.058, 0.120] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 6.861 [6.640, 7.083] | 14.518 [13.915, 15.122] |
| qwen2.5:7b/llama3 | 5 | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 12.000 [12.000, 12.000] | 2.200 [2.000, 2.600] | 0.800 [0.200, 1.400] | 1.200 [0.200, 2.200] | 0.042 [0.000, 0.087] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.010 [0.000, 0.030] | 0.011 [0.000, 0.033] | 0.000 [0.000, 0.001] | 0.000 [0.000, 0.000] | 0.075 [0.061, 0.090] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 9.490 [9.359, 9.618] | 23.376 [22.533, 24.220] |
| mistral/llama3 | 5 | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 12.000 [12.000, 12.000] | 2.000 [2.000, 2.000] | 0.600 [0.200, 1.000] | 1.400 [0.600, 2.000] | 0.158 [0.018, 0.340] | 0.164 [0.050, 0.326] | 0.063 [0.011, 0.114] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.013 [0.000, 0.037] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.096 [0.077, 0.118] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 16.637 [15.785, 17.463] | 32.201 [30.551, 34.632] |
| llama3/qwen2.5:7b | 5 | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 12.000 [12.000, 12.000] | 2.000 [2.000, 2.000] | 0.600 [0.200, 1.000] | 1.400 [0.600, 2.000] | 0.090 [0.000, 0.205] | 0.037 [0.000, 0.087] | 0.322 [0.201, 0.444] | 0.051 [0.007, 0.094] | 0.000 [0.000, 0.000] | 0.022 [0.000, 0.048] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.023 [0.014, 0.032] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 10.175 [9.758, 10.715] | 21.327 [19.011, 24.364] |
| llama3/mistral | 5 | 1.000 [1.000, 1.000] | 0.200 [0.000, 0.600] | 0.000 [0.000, 0.000] | 11.800 [11.400, 12.000] | 2.200 [2.000, 2.600] | 1.400 [1.000, 2.200] | 2.400 [2.000, 3.200] | 0.134 [0.055, 0.216] | 0.013 [0.000, 0.040] | 0.189 [0.135, 0.243] | 0.007 [0.000, 0.021] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.001] | 0.027 [0.023, 0.033] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 9.032 [8.822, 9.242] | 22.202 [20.928, 23.838] |

## Różnice względem warunku bazowego (sparowane po ziarnie kości)

| Warunek | metryka | pary | różnica [95% CI] | istotne | lepiej? |
|---|---|---|---|---|---|
| qwen2.5:7b/llama3 | ukończone gry | 5 | +0.000 [+0.000, +0.000] | nie | - |
| qwen2.5:7b/llama3 | zwycięstwo | 5 | +0.000 [+0.000, +0.000] | nie | - |
| qwen2.5:7b/llama3 | porażka | 5 | +0.000 [+0.000, +0.000] | nie | - |
| qwen2.5:7b/llama3 | liczba tur | 5 | +0.000 [+0.000, +0.000] | nie | - |
| qwen2.5:7b/llama3 | rozpoczęte starcia | 5 | +0.200 [+0.000, +0.600] | nie | - |
| qwen2.5:7b/llama3 | wygrane starcia | 5 | +0.600 [+0.200, +1.000] | tak | tak |
| qwen2.5:7b/llama3 | pokonani wrogowie | 5 | +0.200 [-0.600, +0.800] | nie | - |
| qwen2.5:7b/llama3 | narracja przeczy rzutom | 5 | -0.072 [-0.206, +0.040] | nie | - |
| qwen2.5:7b/llama3 | błędy JSON klasyfikatora akcji (na akcję) | 5 | +0.000 [+0.000, +0.000] | nie | - |
| qwen2.5:7b/llama3 | błędy JSON arbitra (na akcję) | 5 | -0.305 [-0.415, -0.184] | tak | tak |
| qwen2.5:7b/llama3 | zrzuty stanu w narracji GM (na wiadomość) | 5 | -0.008 [-0.024, +0.000] | nie | - |
| qwen2.5:7b/llama3 | ataki na sojuszników (na akcję) | 5 | +0.010 [+0.000, +0.030] | nie | - |
| qwen2.5:7b/llama3 | użycie nieposiadanych przedmiotów (na akcję) | 5 | -0.001 [-0.037, +0.033] | nie | - |
| qwen2.5:7b/llama3 | angielskie słowa w narracji GM | 5 | -0.000 [-0.001, +0.001] | nie | - |
| qwen2.5:7b/llama3 | angielskie słowa u graczy | 5 | +0.000 [+0.000, +0.000] | nie | - |
| qwen2.5:7b/llama3 | powtórzone zdania | 5 | -0.009 [-0.048, +0.029] | nie | - |
| qwen2.5:7b/llama3 | zmyślone rzuty w narracji GM | 5 | +0.000 [+0.000, +0.000] | nie | - |
| qwen2.5:7b/llama3 | zmyślone rzuty u graczy | 5 | +0.000 [+0.000, +0.000] | nie | - |
| qwen2.5:7b/llama3 | średni czas odpowiedzi GM [s] | 5 | +2.628 [+2.294, +2.937] | tak | nie |
| qwen2.5:7b/llama3 | czas gry [min] | 5 | +8.858 [+7.860, +9.665] | tak | nie |
| mistral/llama3 | ukończone gry | 5 | +0.000 [+0.000, +0.000] | nie | - |
| mistral/llama3 | zwycięstwo | 5 | +0.000 [+0.000, +0.000] | nie | - |
| mistral/llama3 | porażka | 5 | +0.000 [+0.000, +0.000] | nie | - |
| mistral/llama3 | liczba tur | 5 | +0.000 [+0.000, +0.000] | nie | - |
| mistral/llama3 | rozpoczęte starcia | 5 | +0.000 [+0.000, +0.000] | nie | - |
| mistral/llama3 | wygrane starcia | 5 | +0.400 [-0.400, +1.000] | nie | - |
| mistral/llama3 | pokonani wrogowie | 5 | +0.400 [-1.000, +1.400] | nie | - |
| mistral/llama3 | narracja przeczy rzutom | 5 | +0.044 [-0.117, +0.283] | nie | - |
| mistral/llama3 | błędy JSON klasyfikatora akcji (na akcję) | 5 | +0.164 [+0.050, +0.326] | tak | nie |
| mistral/llama3 | błędy JSON arbitra (na akcję) | 5 | -0.242 [-0.340, -0.147] | tak | tak |
| mistral/llama3 | zrzuty stanu w narracji GM (na wiadomość) | 5 | -0.008 [-0.024, +0.000] | nie | - |
| mistral/llama3 | ataki na sojuszników (na akcję) | 5 | +0.000 [+0.000, +0.000] | nie | - |
| mistral/llama3 | użycie nieposiadanych przedmiotów (na akcję) | 5 | +0.000 [+0.000, +0.000] | nie | - |
| mistral/llama3 | angielskie słowa w narracji GM | 5 | -0.000 [-0.001, +0.000] | nie | - |
| mistral/llama3 | angielskie słowa u graczy | 5 | +0.000 [+0.000, +0.000] | nie | - |
| mistral/llama3 | powtórzone zdania | 5 | +0.012 [-0.030, +0.052] | nie | - |
| mistral/llama3 | zmyślone rzuty w narracji GM | 5 | +0.000 [+0.000, +0.000] | nie | - |
| mistral/llama3 | zmyślone rzuty u graczy | 5 | +0.000 [+0.000, +0.000] | nie | - |
| mistral/llama3 | średni czas odpowiedzi GM [s] | 5 | +9.776 [+8.750, +10.639] | tak | nie |
| mistral/llama3 | czas gry [min] | 5 | +17.683 [+15.988, +20.372] | tak | nie |
| llama3/qwen2.5:7b | ukończone gry | 5 | +0.000 [+0.000, +0.000] | nie | - |
| llama3/qwen2.5:7b | zwycięstwo | 5 | +0.000 [+0.000, +0.000] | nie | - |
| llama3/qwen2.5:7b | porażka | 5 | +0.000 [+0.000, +0.000] | nie | - |
| llama3/qwen2.5:7b | liczba tur | 5 | +0.000 [+0.000, +0.000] | nie | - |
| llama3/qwen2.5:7b | rozpoczęte starcia | 5 | +0.000 [+0.000, +0.000] | nie | - |
| llama3/qwen2.5:7b | wygrane starcia | 5 | +0.400 [+0.000, +0.800] | nie | - |
| llama3/qwen2.5:7b | pokonani wrogowie | 5 | +0.400 [-0.400, +1.400] | nie | - |
| llama3/qwen2.5:7b | narracja przeczy rzutom | 5 | -0.024 [-0.229, +0.171] | nie | - |
| llama3/qwen2.5:7b | błędy JSON klasyfikatora akcji (na akcję) | 5 | +0.037 [+0.000, +0.087] | nie | - |
| llama3/qwen2.5:7b | błędy JSON arbitra (na akcję) | 5 | +0.017 [-0.204, +0.263] | nie | - |
| llama3/qwen2.5:7b | zrzuty stanu w narracji GM (na wiadomość) | 5 | +0.043 [-0.009, +0.094] | nie | - |
| llama3/qwen2.5:7b | ataki na sojuszników (na akcję) | 5 | +0.000 [+0.000, +0.000] | nie | - |
| llama3/qwen2.5:7b | użycie nieposiadanych przedmiotów (na akcję) | 5 | +0.010 [-0.028, +0.048] | nie | - |
| llama3/qwen2.5:7b | angielskie słowa w narracji GM | 5 | -0.000 [-0.001, +0.000] | nie | - |
| llama3/qwen2.5:7b | angielskie słowa u graczy | 5 | +0.000 [+0.000, +0.000] | nie | - |
| llama3/qwen2.5:7b | powtórzone zdania | 5 | -0.061 [-0.096, -0.028] | tak | tak |
| llama3/qwen2.5:7b | zmyślone rzuty w narracji GM | 5 | +0.000 [+0.000, +0.000] | nie | - |
| llama3/qwen2.5:7b | zmyślone rzuty u graczy | 5 | +0.000 [+0.000, +0.000] | nie | - |
| llama3/qwen2.5:7b | średni czas odpowiedzi GM [s] | 5 | +3.314 [+2.809, +3.855] | tak | nie |
| llama3/qwen2.5:7b | czas gry [min] | 5 | +6.809 [+4.581, +10.012] | tak | nie |
| llama3/mistral | ukończone gry | 5 | +0.000 [+0.000, +0.000] | nie | - |
| llama3/mistral | zwycięstwo | 5 | +0.200 [+0.000, +0.600] | nie | - |
| llama3/mistral | porażka | 5 | +0.000 [+0.000, +0.000] | nie | - |
| llama3/mistral | liczba tur | 5 | -0.200 [-0.600, +0.000] | nie | - |
| llama3/mistral | rozpoczęte starcia | 5 | +0.200 [+0.000, +0.600] | nie | - |
| llama3/mistral | wygrane starcia | 5 | +1.200 [+1.000, +1.600] | tak | tak |
| llama3/mistral | pokonani wrogowie | 5 | +1.400 [+1.000, +1.800] | tak | tak |
| llama3/mistral | narracja przeczy rzutom | 5 | +0.020 [-0.095, +0.117] | nie | - |
| llama3/mistral | błędy JSON klasyfikatora akcji (na akcję) | 5 | +0.013 [+0.000, +0.040] | nie | - |
| llama3/mistral | błędy JSON arbitra (na akcję) | 5 | -0.116 [-0.231, +0.010] | nie | - |
| llama3/mistral | zrzuty stanu w narracji GM (na wiadomość) | 5 | -0.001 [-0.024, +0.021] | nie | - |
| llama3/mistral | ataki na sojuszników (na akcję) | 5 | +0.000 [+0.000, +0.000] | nie | - |
| llama3/mistral | użycie nieposiadanych przedmiotów (na akcję) | 5 | -0.013 [-0.037, +0.000] | nie | - |
| llama3/mistral | angielskie słowa w narracji GM | 5 | -0.000 [-0.001, +0.000] | nie | - |
| llama3/mistral | angielskie słowa u graczy | 5 | +0.000 [+0.000, +0.001] | nie | - |
| llama3/mistral | powtórzone zdania | 5 | -0.057 [-0.093, -0.029] | tak | tak |
| llama3/mistral | zmyślone rzuty w narracji GM | 5 | +0.000 [+0.000, +0.000] | nie | - |
| llama3/mistral | zmyślone rzuty u graczy | 5 | +0.000 [+0.000, +0.000] | nie | - |
| llama3/mistral | średni czas odpowiedzi GM [s] | 5 | +2.171 [+1.950, +2.352] | tak | nie |
| llama3/mistral | czas gry [min] | 5 | +7.684 [+6.780, +8.951] | tak | nie |

Uwaga: LLM nie jest ziarnowany, więc parowanie po ziarnie kości redukuje tylko część szumu; wnioski wymagają kilkunastu gier na warunek.
