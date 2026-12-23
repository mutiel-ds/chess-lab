# chess-lab

Motor de ajedrez con red neuronal (policy + value) y MCTS, escrito para aprender cada pieza.
Los objetivos, la arquitectura y los hitos están en [`SPEC.md`](SPEC.md); las decisiones, en
[`docs/decisions/`](docs/decisions/).

Estado: hito 1 (base) terminado; hito 2 (supervisado) en construcción. Por ahora hay un jugador aleatorio, un alfa-beta de referencia,
una arena, un adaptador UCI, un envoltorio de `fastchess` para medir contra Stockfish, el encoder, un
lector de partidas de Lichess, el dataset de posiciones, la red (todavía sin entrenar) y un jugador que elige con ella, sin búsqueda.

## Instalación

Requiere [uv](https://docs.astral.sh/uv/) y Python 3.13 o superior. Funciona en Windows, macOS y
Linux.

```
uv sync --extra cuda    # Windows o Linux con GPU NVIDIA (descarga unos 2 GB)
uv sync --extra cpu     # macOS (incluye MPS) o equipos sin GPU NVIDIA
```

Hay que indicar siempre uno de los dos: `uv sync` a secas desinstala PyTorch (ver
[`docs/decisions/0010`](docs/decisions/0010-pytorch-y-dispositivos.md)). Para comprobar que PyTorch
calcula bien en la GPU de este equipo:

```
uv run python scripts/check_device.py
```

## Lint y tests

```
uv run ruff check
uv run ruff format --check
uv run mypy
uv run pytest
```

`uv run mypy` comprueba los tipos de `src/` y `scripts/` en modo estricto (ver `docs/decisions/0009`).

Mutation testing (lento; ver `docs/decisions/0004`):

```
uv run python scripts/mutation_run.py --base origin/main    # solo los módulos que cambia tu rama
uv run python scripts/mutation_run.py                       # todo el proyecto
uv run python scripts/mutation_report.py                    # resumen y mutantes supervivientes
```

En Windows, añade `--max-children 2` a `mutation_run.py`: con el paralelismo por defecto
aparecen timeouts falsos. En el CI, cada PR prueba solo los módulos que cambia; `main`, todos.

## Encoder

`chess_engine.encoding` traduce entre `python-chess` y la red, siempre desde el punto de vista de quien
mueve (con negras, espejo vertical):

```python
import chess
from chess_engine.encoding.moves import index_to_move, legal_mask, move_to_index
from chess_engine.encoding.planes import encode_board

board = chess.Board()
planes = encode_board(board)  # float32 [20, 8, 8]: [plano, fila, columna]
mask = legal_mask(board)  # bool [4168], True en las jugadas legales
index = move_to_index(chess.Move.from_uci("e2e4"), board.turn)
move = index_to_move(index, board)  # e2e4
```

El orden de los planos y la fórmula de los índices están en
[`docs/decisions/0002`](docs/decisions/0002-codificacion-de-jugadas-y-orientacion.md).

## Datos

```
uv run python scripts/fetch_games.py configs/data/lichess_2026-09_train.yaml
```

Lee en streaming el volcado mensual de Lichess, sin bajarlo entero, y para al completar el cupo. Se
queda con las primeras partidas que cumplen los filtros: ambos jugadores por encima de 2000, sin bullet,
con `[%eval]`, y sin bots, abandonos ni infracciones de las reglas. Escribe
`<datos>/raw/<nombre>.pgn.zst` y un manifiesto JSON con el origen, los filtros y los descartes. La
carpeta de datos es `CHESS_LAB_DATA_DIR` o `data_dir` en `configs/local.yaml`; por defecto, `data/`
(fuera de Git). Ver [`docs/decisions/0013`](docs/decisions/0013-lector-de-volcados-de-lichess.md).

Validación y test salen de reservas de 40.000 partidas: `configs/data/lichess_2026-10_pool.yaml` y
`configs/data/lichess_2026-11_pool.yaml`. Para convertir las partidas en posiciones listas para entrenar:

```
uv run python scripts/build_dataset.py configs/data/datasets/lichess_2026-09_train.yaml
uv run python scripts/build_dataset.py configs/data/datasets/lichess_2026-10_val.yaml
```

Hay que empezar por train, porque validación se compara con él. El resultado queda en
`<datos>/processed/<nombre>/`:

| Conjunto | Mes | Partidas | Posiciones | Tamaño |
|---|---|---|---|---|
| train | 2026-09 | 100.000 | 7.638.964 | 1,79 GB |
| validación | 2026-10 | 5.000 (1 de cada 8) | 386.875 | 90 MB |

El 81,9 % de las posiciones de validación no aparece en train. El test (2026-11) se reserva para el cierre
del hito, y `open_dataset` no lo abre sin pedirlo expresamente. Ver
[`docs/decisions/0015`](docs/decisions/0015-dataset-de-posiciones.md).

## Red

ResNet de 6 bloques y 64 filtros (531.028 parámetros), con cabeza de policy (4168 logits) y de value (3
logits: victoria, tablas, derrota). Se construye desde `configs/models/resnet6x64.yaml` con
`build_network`, y los checkpoints no dependen del dispositivo. Todavía no está entrenada. Ver
[`docs/decisions/0014`](docs/decisions/0014-red-del-hito-2.md).

## Jugador con red

Juega la jugada legal más probable según la policy, sin búsqueda. Con `--temperature` mayor que 0 sortea
la jugada según sus probabilidades, y `--seed` hace repetible el sorteo. Para probarlo antes de entrenar,
con pesos aleatorios (juega legal, pero no tiene ninguna fuerza que medir):

```
uv run python scripts/init_checkpoint.py configs/models/resnet6x64.yaml --seed 0
uv run python scripts/arena.py configs/arena/network_vs_random.yaml
uv run python -m chess_engine.uci --player network --checkpoint checkpoints/resnet6x64_seed0.pt
```

El último comando lo arranca como motor UCI. Ver
[`docs/decisions/0016`](docs/decisions/0016-jugador-de-red-sin-busqueda.md).

## Arena

```
uv run python scripts/arena.py configs/arena/random_vs_random.yaml
```

Juega cada apertura con los colores cambiados y deja el PGN y el resumen (pentanomial, Elo e IC 95 %)
en `results/`. Ver [`docs/decisions/0006`](docs/decisions/0006-arena-y-estadistica.md).

## Binarios externos (Stockfish y fastchess)

Los binarios no van en el repo ni tienen ruta fija: se localizan por configuración.

1. Copia `configs/local.example.yaml` a `configs/local.yaml` (ignorado por Git) y pon las rutas:

   ```yaml
   # Windows (barras normales, o comillas simples si usas contrabarras)
   stockfish: C:/Users/tu-usuario/herramientas/stockfish/stockfish-windows-x86-64-avx2.exe
   fastchess: C:/Users/tu-usuario/herramientas/fastchess/fastchess.exe

   # macOS (Homebrew o una descarga; "~" se expande)
   # stockfish: /opt/homebrew/bin/stockfish
   # fastchess: ~/herramientas/fastchess/fastchess
   ```

2. Alternativa o refuerzo: las variables de entorno `CHESS_LAB_STOCKFISH` y `CHESS_LAB_FASTCHESS`
   tienen prioridad sobre el fichero.
3. Los tests que necesitan los binarios reales llevan el marcador `external` y se saltan solos si no
   están configurados (así el CI y `mutmut` no los ejecutan). En local:

   ```
   uv run pytest -m external
   ```

Si falta una ruta o el fichero no existe, el error dice qué variable o qué clave hay que poner.

## Partidas con fastchess

```
uv run python scripts/fastchess_match.py configs/fastchess/equivalence_ab2_vs_ab3.yaml
uv run python scripts/fastchess_match.py <config> --dry-run     # solo imprime la línea de comandos
```

Lanza `fastchess` (con `subprocess`, sin `shell`), lee el PGN que escribe y calcula la estadística por
pares con `eval/stats.py`, igual que la arena. Deja `games.pgn`, `summary.txt`, `fastchess.log` y
`command.txt` en `results/<config>/`. Para comparar dos PGN partida a partida (arena contra
`fastchess`): `uv run python scripts/compare_games.py <pgn arena> <pgn fastchess> --player ab2`.
Decisiones y resultados de la comparación en
[`docs/decisions/0008`](docs/decisions/0008-fastchess-y-calibracion.md).

## Resultados

Todavía no hay mediciones del motor de red neuronal. Las filas son el control de cordura de la arena,
la escalera de rivales baratos (alfa-beta de referencia contra aleatorio) y la calibración del
alfa-beta contra Stockfish.

| Versión | Rival | Partidas | Control | Resultado | Puntuación e IC 95 % |
|---|---|---|---|---|---|
| aleatorio | aleatorio | 400 | sin búsqueda | W20 D348 L32 | 48,50 % (46,71 % a 50,29 %) |
| alfa-beta `21e89e1` | aleatorio | 240 (120 pares, 240 distintas) | alfa-beta d=3 + quiescencia; aleatorio sin búsqueda; sin límite de tiempo | W240 D0 L0 | 100,00 % (96,90 % a 100,00 %, Wilson); Elo no definido, cota inferior +597,9 |
| alfa-beta d=2 | alfa-beta d=3 | 80 (40 pares; arena y `fastchess` dan las 80 partidas idénticas) | con quiescencia; reloj 300+5 sin efecto | W0 D71 L9 | 44,38 % (40,71 % a 48,04 %); Elo −39,3 (−65,3 a −13,6) |
| alfa-beta d=3 | Stockfish 19, `UCI_Elo`=1320 | 200 (100 pares) | alfa-beta 900+5 (ignora el reloj); Stockfish 10+0.1, `Threads`=1, `Hash`=16; 4 partidas en paralelo | W58 D2 L140 | 29,50 % (23,40 % a 35,60 %); Elo −151,3 (−206,0 a −103,0): ≈ 1169 (1114 a 1217) en la escala `UCI_Elo` |
| alfa-beta d=4 | Stockfish 19, `UCI_Elo`=1320 | 100 (50 pares) | igual, 6 partidas en paralelo | W31 D5 L64 | 33,50 % (25,00 % a 42,00 %); Elo −119,1 (−190,8 a −56,1): ≈ 1201 (1129 a 1264) en la escala `UCI_Elo` |

**Cómo leer las filas de Stockfish**: la escala `UCI_Elo` de Stockfish se calibró contra otros motores
a un control largo (la documentación habla de 120 s + 1 s) y anclada a CCRL 40/4; aquí se juega a un
control mucho más corto contra un solo rival, en el extremo bajo de la escala. El «≈ 1169» es
`1320` más la diferencia medida: **una referencia, no un Elo absoluto** (ni FIDE, ni Lichess, ni CCRL).
Stockfish con límite de fuerza no tiene semilla, así que repetir el comando da otra muestra. d=3 y d=4
no se distinguen: los intervalos se solapan. Detalle y limitaciones en
[`docs/decisions/0008`](docs/decisions/0008-fastchess-y-calibracion.md).

Reproducir (Windows, 24 hilos; `fastchess` y Stockfish configurados como se explica arriba):

```
# alfa-beta d=3 contra aleatorio: 9,5 min, semilla 20261217
uv run python scripts/arena.py configs/arena/random_vs_alphabeta.yaml

# equivalencia arena y fastchess: 4 min 26 s la arena, 74 s fastchess, y la comparación
uv run python scripts/arena.py configs/arena/equivalence_ab2_vs_ab3.yaml
uv run python scripts/fastchess_match.py configs/fastchess/equivalence_ab2_vs_ab3.yaml
uv run python scripts/compare_games.py results/equivalence/arena/games.pgn results/equivalence/fastchess/games.pgn --player ab2

# calibración contra Stockfish: 17 min (d=3) y 12 min (d=4)
uv run python scripts/fastchess_match.py configs/fastchess/calibration_ab_d3_vs_sf1320.yaml
uv run python scripts/fastchess_match.py configs/fastchess/calibration_ab_d4_vs_sf1320.yaml
```

## Licencia

[GPL-3.0](LICENSE).
