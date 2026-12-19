# 0008 — fastchess, equivalencia con la arena y calibración contra Stockfish

- Fecha: 2026-12-17
- Estado: aceptada (2026-12-17)
- Relacionada: `SPEC.md` §3 y §6; 0005 (alfa-beta); 0006 (arena y estadística); 0007 (adaptador UCI)

## 1. Configuración local de binarios

- **Decisión**: Stockfish y `fastchess` se localizan con `src/chess_engine/tools.py`. Orden de
  búsqueda: variable de entorno (`CHESS_LAB_STOCKFISH`, `CHESS_LAB_FASTCHESS`) y, si no existe, la
  clave del mismo nombre de `configs/local.yaml` (ignorado por Git; plantilla en
  `configs/local.example.yaml`). Las rutas se leen con `pathlib` (`~` se expande). Si falta la
  configuración o el fichero no existe, el error dice qué variable o clave hay que poner.
- **Alternativas**: buscar en el `PATH`; rutas fijas en los YAML de experimentos.
- **Por qué**: el `PATH` no distingue versiones y en Windows suele no incluir esas carpetas; una
  ruta fija en un YAML del repo rompe en el Mac mini. El fichero local más la variable de entorno
  permiten usar otra instalación sin tocar el repo (p. ej. en CI o en otro equipo).
- **Tests con binarios reales**: marcador `external` (`@pytest.mark.external("fastchess")`). Se saltan
  solos si la herramienta no está configurada (`tests/conftest.py`), así que ni el CI ni `mutmut` los
  ejecutan. Una herramienta configurada pero mal (ruta inexistente) no se salta: el test falla con el
  mensaje de arreglo. En local: `uv run pytest -m external`.

## 2. Envoltorio de fastchess

`src/chess_engine/eval/fastchess.py` y `scripts/fastchess_match.py` (YAML en `configs/fastchess/`).

- **Decisión**: construye la línea de comandos como **lista de argumentos** (`subprocess.run`, sin
  `shell=True`), con las aperturas de `openings/openings.epd` en orden secuencial, `-repeat`
  (colores cambiados) y `-pgnout ... notation=san append=false`. Los motores propios se lanzan con
  `cmd=<sys.executable> args="-m chess_engine.uci --player ..."`; Stockfish con `option.X=Y`.
  El resultado **se lee del PGN** (`chess.pgn`) y la estadística sale de `eval/stats.py` por pares
  (misma que la arena), no del texto de `fastchess`. Se guardan `games.pgn`, `summary.txt`,
  `fastchess.log` y `command.txt` en `results/<config>/`.
- **Por qué el PGN**: el formato de texto de `fastchess` cambia entre versiones y su fórmula da
  `-inf`/`nan` en resultados extremos (visto en una prueba); `stats.py` usa Wilson (0006 §3).
- **Los pares se forman por la etiqueta `Round`**, no por el orden del fichero: con
  `-concurrency` mayor que 1 las partidas se escriben en el orden en que terminan.
- **Partidas no normales**: el resumen cuenta las partidas cuyo `Termination` no es `normal`
  (pérdida por tiempo, jugada ilegal, caída). Una calibración con alguna debe revisarse (ver §4).

### Comportamientos de fastchess 1.8.3 que no son nuestros (documentados, no parcheados)

- **`-each tc=` pisa el `tc=` de cada motor**, esté donde esté en la línea. Por eso el control de
  tiempo se escribe en el bloque de cada motor y no se usa `-each`. Visto en una prueba: con
  `tc=900+5` en el motor y `-each tc=10+0.1`, el motor jugaba a 10+0.1.
- **Escribe un `config.json` en su directorio de trabajo al terminar**, aunque se pase
  `-autosaveinterval 0`. Se ejecuta con `cwd` en el directorio de resultados (ignorado por Git) y
  `config.json` está en `.gitignore`.
- Con más rondas que aperturas, el libro **da la vuelta** (la ronda 41 repite la apertura de la 1).
- Los comentarios del PGN llevan el motivo del final tras una coma (`Draw by 3-fold repetition`,
  `White mates`, `White loses on time (100ms overrun)`); cuando los dos motores tienen `tc` distinto, el
  PGN usa `WhiteTimeControl`/`BlackTimeControl` en lugar de `TimeControl`.

## 3. Equivalencia arena ↔ fastchess

Dos jugadores deterministas: alfa-beta d=2 (`ab2`) contra d=3 (`ab3`), con quiescencia, en las 40
aperturas y con colores cambiados: 80 partidas. Control `300+5` en `fastchess` (nuestros motores
ignoran el reloj; nadie pierde por tiempo) y sin reloj en la arena. Misma semántica de tablas
(tercera repetición y regla de 50 reclamadas).

```
uv run python scripts/arena.py configs/arena/equivalence_ab2_vs_ab3.yaml
uv run python scripts/fastchess_match.py configs/fastchess/equivalence_ab2_vs_ab3.yaml
uv run python scripts/compare_games.py results/equivalence/arena/games.pgn results/equivalence/fastchess/games.pgn --player ab2
```

**Resultado: 80 de 80 partidas idénticas jugada a jugada** (mismas aperturas, mismas jugadas,
mismo resultado), 0 diferencias y 0 partidas sin pareja. Las dos dan W0 D71 L9 para `ab2`
(44,38 %, IC 95 % 40,71 % a 48,04 %; Elo −39,3, IC −65,3 a −13,6). Terminaciones: 71 por triple
repetición, 6 mates de blancas y 3 de negras. Tiempos en este equipo (Windows, 24 hilos): arena en
Python, secuencial, 4 min 26 s; `fastchess`, 4 partidas en paralelo, 74 s (se ejecutó dos veces con
el mismo resultado).

- **Qué cubre**: el adaptador UCI, la lectura de aperturas EPD, la reclamación de tablas (71 partidas
  acaban así), el mate y la lectura/escritura de PGN. En 80 partidas no hay diferencias, así que no
  hubo nada que arreglar ni que documentar como distinto.
- **Qué no cubre**: finales por material insuficiente, ahogado, o regla de 50 jugadas (no ocurren en
  este conjunto); promociones; enroque (puede haber, pero no se ha contado); motores no
  deterministas; adjudicaciones de `fastchess` (no se activan aquí). `tests/test_compare.py` comprueba
  que el comparador sí detecta y explica una diferencia. 71 de 80 partidas son tablas por
  repetición porque alfa-beta no evita repetir: la prueba es válida pero poco variada.
- **Conclusión**: para jugadores deterministas con reloj holgado la arena en Python y `fastchess`
  son intercambiables. La arena sirve para rivales baratos (aleatorio, alfa-beta); `fastchess` es
  obligatorio para Stockfish, para concurrencia y para SPRT.

## 4. Calibración contra Stockfish

### Metodología

- **Rival**: Stockfish 19, `UCI_LimitStrength=true`, `UCI_Elo=1320` (el mínimo de la escala),
  `Threads=1`, `Hash=16`. Control de Stockfish: `10+0.1`.
- **Alfa-beta**: d=3 y d=4 con quiescencia, con reloj `900+5` (lo ignora; solo evita que lo pierda).
- **Aperturas**: las 40 de `openings.epd`, con colores cambiados; el libro da la vuelta cuando hay
  más rondas que aperturas.
- **Concurrencia**: 4 partidas (d=3) o 6 (d=4) en un equipo de 24 hilos: cada partida usa dos
  procesos de un hilo, así que ningún reloj de Stockfish compite por CPU.
- **Estimación**: con `x` = puntuación de alfa-beta contra Stockfish, `Elo(alfa-beta) = 1320 +
  Elo_logístico(x)`, con el IC normal de pentanomial de `stats.py`. Si la puntuación toca 0 o 1 solo
  se da la cota (0006 §3), nunca un número.
- **Por qué `10+0.1` para Stockfish**: con `UCI_LimitStrength` Stockfish convierte `UCI_Elo` en un
  nivel de habilidad y elige jugada entre sus candidatas a poca profundidad; aun así la búsqueda
  consume el tiempo que le dan (en una prueba, ~0,4 s por jugada a 10+0.1). Es un compromiso entre
  coste y fidelidad a la escala, que se calibró con controles más largos (ver limitaciones).
- **Por qué reloj propio para alfa-beta**: una prueba piloto de d=3 con 10+0.1 para los dos perdió 6 de
  200 partidas por tiempo (todas de alfa-beta), y d=4 pierde casi todas. Eso mide el reloj, no la
  fuerza. Hay que dar el `tc` en el bloque de cada motor (ver §2).

### Resultados (Windows, Stockfish 19, `fastchess` alpha 1.8.3)

| Alfa-beta | Partidas | W/D/L | Puntuación (IC 95 %) | Elo respecto a 1320 | Elo en la escala `UCI_Elo` | Tiempo |
|---|---|---|---|---|---|---|
| d=3 | 200 (100 pares) | 58/2/140 | 29,50 % (23,40 % a 35,60 %) | −151,3 (−206,0 a −103,0) | ≈ 1169 (1114 a 1217) | 17 min 14 s |
| d=4 | 100 (50 pares) | 31/5/64 | 33,50 % (25,00 % a 42,00 %) | −119,1 (−190,8 a −56,1) | ≈ 1201 (1129 a 1264) | 12 min 25 s |

0 partidas no normales en las dos. Pentanomial d=3: [48, 1, 43, 1, 7]; d=4: [19, 4, 22, 1, 4].
Pilotos descartados (en `results/`, fuera de Git): d=3 con 10+0.1 para los dos, 52/3/145, 26,75 %,
con 6 pérdidas por tiempo de alfa-beta.

- **d=4 se midió con 50 pares, no 100**, para no pasar de ~45 min; por eso su IC es más ancho.
- **No se puede afirmar que d=4 mejore a d=3**: los intervalos se solapan casi por completo
  (−206 a −103 frente a −191 a −56). Habría que medirlos entre sí (SPRT) o con más partidas.
- Ninguna puntuación es extrema, así que ambas estimaciones son puntuales.

### Limitaciones (importan para citar el número)

- **La escala `UCI_Elo` es una referencia, no un Elo absoluto.** Según la
  [documentación de Stockfish](https://github.com/official-stockfish/Stockfish/wiki/UCI-&-Commands),
  se calibró contra otros motores a un control largo (la página dice 120 s + 1 s; versiones
  anteriores, 60 s + 0,6 s), anclada a CCRL 40/4. No es Elo FIDE, ni de Lichess, ni de CCRL. Aquí se usa
  un control más corto y un solo rival; no se ha verificado cuánto desplaza eso la escala.
- Un solo rival (Stockfish a 1320), en el extremo bajo de su escala, donde el error de la
  calibración es mayor y las partidas son muy distintas de las de un humano.
- Stockfish con límite de fuerza **no es reproducible** (elige con azar y no hay semilla), así que
  repetir el comando da otra muestra. Los números de arriba son una muestra, no el valor verdadero.
- Con 100 rondas el libro (40 aperturas) se repite 2,5 veces: alfa-beta es determinista, pero
  Stockfish no, de modo que las partidas difieren; aun así los pares de la misma apertura no son
  independientes del todo y el IC puede ser algo optimista.
- Las posiciones iniciales son de teoría de aperturas, no equilibradas medidas con un motor (0006 §4).
- Elo logístico con la fórmula de `stats.py`; con puntuaciones lejos del 50 % el error crece.

## 5. Pendiente

Aplazado para más adelante (decisión del 2026-12-17); la calibración actual sirve de referencia para
el hito 1:

- Subir d=4 a 100 pares (≈25 min más) o medirlo directamente contra d=3 con SPRT.
- Repetir con un control más largo para Stockfish (p. ej. 60+0.6, más cercano al de su calibración).
  Costaría 6 veces más tiempo por partida.
- Añadir un segundo rival de la escalera (`UCI_Elo` 1500 o 1800) cuando haya motores más fuertes.
