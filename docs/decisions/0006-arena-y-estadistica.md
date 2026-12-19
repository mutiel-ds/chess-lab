# 0006 — Arena mínima y estadística de partidos

- Fecha: 2026-12-16
- Estado: aceptada (2026-12-17)
- Relacionada: `SPEC.md` §6; `CLAUDE.md` (Evaluación); 0003; 0004

La arena en Python sirve para medir rivales baratos del hito 1. El SPRT lo hará `fastchess`, así que
siempre que hay elección se copia su comportamiento.

## 1. Pares de partidas

- **Decisión**: cada apertura se juega dos veces con los colores cambiados. Las aperturas se recorren
  en el orden del fichero y se repiten si hay más pares que aperturas. Ejecución secuencial.
- **Ojo**: con jugadores deterministas (alfa-beta a profundidad fija), repetir apertura repite las
  partidas: no aportan información y el IC sale más estrecho de lo real. El resumen informa de las
  «partidas distintas»; si son menos que las jugadas, el IC no es fiable.

## 2. Pentanomial

- **Decisión**: la unidad estadística es el par (0, 0,5, 1, 1,5 o 2 puntos). Con `x = puntos / 2`,
  `s = media(x)`, `var` = varianza poblacional de `x` entre pares y `N` pares:
  `IC 95 % = s ± 1,959964 · √(var / N)`. Son las fórmulas y la constante de `fastchess`.
- **Alternativa**: trinomial (W/D/L), con cada partida como muestra independiente.
- **Por qué**: las dos partidas de un par no son independientes. Comparten apertura: si la posición
  favorece a un color, el resultado de una partida dice algo del de la otra (quien gana con las
  ventajosas blancas tiende a perder con las negras). Tratar 2N partidas como independientes calcula
  mal la varianza; normalmente la infla, porque esa ventaja se cancela dentro del par.
- **Elo**: `−400 · log10(1/s − 1)`; el IC se obtiene transformando los extremos del IC de `s`. El
  `+/-` del resumen es la semianchura de ese intervalo en Elo, como la que imprime `fastchess`.

## 3. Resultados extremos

El intervalo normal no sirve cuando `s` es 0 o 1 (varianza 0), cuando se sale de (0, 1) o cuando todos
los pares son iguales (anchura 0, falsa certeza).

- **Decisión**: en esos casos se usa el intervalo de **Wilson** al 95 % con `p = s` y `n = N` pares.
  - Si el intervalo normal llega a 1, no hay estimación puntual de Elo, solo la **cota inferior**;
    si llega a 0, solo la superior; si llega a ambos, las dos cotas.
  - Si todos los pares son iguales pero `0 < s < 1`, se da el Elo con el intervalo de Wilson.
  - Nunca se devuelve infinito ni NaN.
- **Alternativa**: Clopper-Pearson.
- **Por qué Wilson**: admite puntuaciones fraccionarias sin inventar un número entero de «éxitos», no
  necesita `scipy`, y para una variable en [0, 1] es del lado prudente (su varianza es como mucho
  `p(1 − p)`). Además una puntuación casi perfecta nunca da una cota más fuerte que una perfecta,
  cosa que sí pasaría mezclando el intervalo normal con una cota exacta solo en `s = 1`.
- **Detalle**: la cota es el extremo de un intervalo bilateral al 95 % (97,5 % unilateral).
- **Diferencia con `fastchess`**: en estos casos su fórmula da infinito o anchura 0.

## 4. Aperturas

- **Decisión**: `openings/openings.epd`, una FEN **completa (6 campos, con contadores)** por línea.
  `fastchess` la carga como libro `format=epd`. El origen son las jugadas de `openings/openings.txt`
  (40 líneas conocidas, de 4 a 8 plies), convertidas con `scripts/build_openings.py`; un test
  comprueba que ambos ficheros coinciden.
- **Alternativas**: EPD de 4 campos (pierde los contadores); libro PGN; una suite externa (UHO, 8moves).
- **Limitación**: «equilibradas» es criterio de teoría de aperturas, no está medido con un motor. Con
  motores fuertes convendrá una suite estándar.

## 5. Reclamación de tablas

- **Decisión**: `play_game(..., claim_draws=False)` mantiene el comportamiento anterior; la arena usa
  `True`. La partida es tablas cuando una posición **ha aparecido** tres veces o van 100 medias
  jugadas sin captura ni movimiento de peón. El mate en la jugada 100 gana.
- **Alternativa**: `board.outcome(claim_draw=True)` de `python-chess`.
- **Por qué no**: permite reclamar una jugada antes, cuando alguna jugada legal *produciría* las
  tablas. `fastchess` solo las declara cuando ya están en el tablero.
- **Diferencia conocida**: si se cumplen a la vez las 50 jugadas y ahogado o material insuficiente,
  `fastchess` anota 50 jugadas y aquí se anota el otro motivo. El resultado es el mismo.

## 6. Configuración y salidas

- `configs/arena/*.yaml`; el primer jugador es el evaluado y el segundo el rival. Los jugadores se
  crean por nombre en `players/registry.py`; cada uno deriva su semilla de la del experimento.
- `results/<config>/games.pgn` y `summary.txt`, fuera de Git.

## Pendiente

- ~~Contrastar un PGN y un resumen con `fastchess` real~~: hecho en [0008](0008-fastchess-y-calibracion.md) §3
  (80 de 80 partidas idénticas).
