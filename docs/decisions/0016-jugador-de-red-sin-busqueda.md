# 0016 — Jugador de red sin búsqueda

- Fecha: 2026-12-22
- Estado: aceptada (2026-12-23)
- Relacionada: 0002; 0003 §1 y §2; 0007; 0008; 0010; 0012 §5; 0014; `SPEC.md` §4

Código en `src/chess_engine/players/` (`evaluation.py`, `network_evaluator.py`, `search.py`,
`network_player.py`), `uci/__main__.py`, `eval/fastchess.py` y `scripts/init_checkpoint.py`.

## 1. Evaluar y elegir son dos piezas

- **Decisión**: `NetworkEvaluator.evaluate(boards)` recibe un lote de tableros y devuelve una
  `Evaluation` por tablero: las jugadas legales (ordenadas por índice de policy), sus
  probabilidades y el WDL (victoria, tablas, derrota) de quien mueve. Una sola pasada de la red por
  lote. `Evaluator` es un `Protocol` en `evaluation.py`, que no importa PyTorch.
- **Sin caché ni colas**: no hay medidas que las pidan. Si el MCTS las necesita, se añaden detrás de
  esta interfaz.
- **Por qué dos piezas**: la elección (argmax, temperatura) se prueba sin red, con evaluaciones
  inventadas, y el MCTS reutiliza el evaluador tal cual.

## 2. Enmascarar antes del softmax

- **Decisión**: el softmax se calcula **solo sobre los logits de las jugadas legales** (se recogen sus
  índices y se normaliza). Es lo mismo que poner `-inf` a las ilegales, sin tocar el vector. Una
  jugada ilegal no puede quitar probabilidad, por grande que sea su logit; hay un test con un logit
  de 10⁴ en una jugada ilegal.
- **Logits no finitos**: se comprueba **toda la fila** de policy y de value, no solo las jugadas
  legales. Un NaN en cualquier sitio indica una red rota, y un NaN en una jugada ilegal no debería
  pasar por «inofensivo». El error es un `ValueError` con la FEN del tablero.
- Un tablero sin jugadas legales es un `ValueError`: el evaluador no resuelve finales de partida (eso
  lo hará el MCTS con las reglas).
- El softmax se hace en `float64`, restando el máximo: con logits grandes no desborda.

## 3. Contrato `Search`

- **Decisión**: `Search.select_move(board, evaluator) -> chess.Move`. Recibe **el evaluador**, no una
  evaluación. `NoSearch` lo llama una vez con un lote de un tablero y elige con `choose(board,
  evaluation)`.
- **Alternativa (la del encargo)**: que `Search` reciba la posición y *la evaluación ya hecha*. Es más
  simple para «sin búsqueda», pero el MCTS evalúa cientos de posiciones por jugada, así que ese
  contrato habría que cambiarlo en el hito 3. `SPEC.md` §4 dice «posición + red → jugada»; con el
  evaluador en la firma se cumple al pie de la letra.
- **Qué queda abierto para el MCTS** (a decidir con quien lo escriba):
  - Límites de simulaciones o de tiempo (0003 §1 y 0007): hoy `select_move` no los recibe.
  - Salida: solo devuelve la jugada. El self-play necesitará también la distribución de visitas
    (objetivo de policy); probablemente un método aparte o un tipo de resultado más rico.
  - Estado entre jugadas (reutilizar el árbol): hoy `Search` no tiene `new_game()`.
  - Temperatura por jugada (p. ej. τ=1 las primeras jugadas y 0 después) y ruido de Dirichlet en la
    raíz.
  - Lectura de `stop` en otro hilo (0007) y evaluación en lotes entre partidas en paralelo.
  - Posiciones terminales dentro del árbol: el evaluador las rechaza; las debe resolver el MCTS.

## 4. Elección de jugada

- **Por defecto** la jugada legal más probable (0012 §5). **Desempate determinista**: el menor índice
  de policy. No depende del orden en que `python-chess` genere las jugadas ni del orden en que
  llegan en la `Evaluation`. Un empate exacto es raro con pesos reales, pero con una red recién
  inicializada o con logits saturados puede ocurrir.
- **Temperatura T > 0**: se muestrea con probabilidad ∝ `p^(1/T)` (equivale a `softmax(logits/T)`),
  calculado con logaritmos para que una probabilidad que se anula no dé `NaN`. `T = 0` es el argmax.
  `T` negativa, `NaN` o infinita es un `ValueError`.
- **Generador propio** (`random.Random(seed)`), sembrado una vez al construir. `new_game()` **no lo
  reinicia** (0003 §2): si lo hiciera, todas las partidas de un match con muestreo serían iguales.
  Con `T = 0` no se consume el generador.
- **Semilla**: si no se da, la del experimento (`default_seed` del registro, `--seed` en UCI).
- Si `fastchess` reinicia el proceso entre partidas, la secuencia vuelve a empezar (como en 0007).

## 5. La red, el dispositivo y el historial

- `load_network_player(checkpoint, device, temperature, seed)`: `load_checkpoint`, `resolve_device`
  (sin caída silenciosa a CPU, 0010 §2), red en modo evaluación y `torch.inference_mode()`. El
  evaluador mueve la red al dispositivo (modifica el objeto que recibe).
- **El tablero no se modifica** y se pasa tal cual a `encode_board`, así que los planos de repetición
  usan su historial. Un test lo comprueba con la `ForcedNetwork` de los tests, que guarda la entrada.
- **Nombre**: `network(<nombre del fichero sin extensión>)`, con `,T=…,seed=…` si hay muestreo. No
  incluye la ruta (acaba en PGN y en resultados).

## 6. Registro, UCI y fastchess

- **Registro**: tipo `network` con `checkpoint` (obligatorio), `device` (por defecto `auto`),
  `temperature` (0) y `seed`.
- **UCI**: `python -m chess_engine.uci --player network --checkpoint X [--device cpu|cuda|mps|auto]
  [--temperature T] [--seed S]`. Una opción que no corresponde al jugador (`--checkpoint` con
  `--player random`, `--depth` con `network`) da un error que nombra la opción; `--seed` sirve a
  `random` y a `network`. Falta `--checkpoint`, fichero inexistente y dispositivo no disponible
  también son errores de uso, no trazas.
- **fastchess**: `engine_from_spec` admite `type: network`. Se lanza desde la carpeta de resultados
  (0008 §2), así que la ruta del checkpoint se resuelve contra la raíz del repo y se pasa absoluta.
  **Las rutas con espacios se rechazan**: `fastchess` parte `args=` por espacios y no hay forma de
  entrecomillar (el ejecutable de Python tiene el mismo límite desde 0008).
- `scripts/arena.py` y `scripts/fastchess_match.py` resuelven `checkpoint` contra la raíz, como el
  resto de rutas de sus YAML.
- **Cambio en tests existentes**: `tests/test_fastchess.py` fija la lista de tipos de motor y
  `tests/test_uci_cli.py` el texto de la ayuda y el mensaje de `--depth` con `random`. El primero se
  actualizó en el commit de tests en rojo y los otros dos en commits propios, porque el contrato
  creció; no se debilitó ninguno.

## 7. Arranque sin PyTorch

- **Decisión**: la fábrica `network` importa `network_player` (y con él `torch`) dentro de la
  función. `players/__init__.py` no exporta `NetworkPlayer`.
- **Por qué**: aleatorio y alfa-beta arrancan en milisegundos y el CI de la arena no necesita PyTorch.
  Un test en un proceso aparte (`python -I -c …`) comprueba que `torch` no está en `sys.modules` tras
  importar el registro, la arena, `fastchess` y ejecutar `python -m chess_engine.uci` con esos dos
  jugadores; otro comprueba que con `network` sí está (si no, el primero pasaría en vacío).
- **Coste**: un `import` dentro de una función. Es el único sitio.

## 8. `scripts/init_checkpoint.py`

`uv run python scripts/init_checkpoint.py configs/models/resnet6x64.yaml --seed 0` escribe
`checkpoints/resnet6x64_seed0.pt` (ignorado por Git) con pesos aleatorios reproducibles y
`metadata` `{init: random, seed, model_config_file}`, sin rutas locales. No sobrescribe sin `--force`.
Sirve para probar todo el camino antes de entrenar; **un jugador con esos pesos no tiene ninguna
fuerza que medir**.

## 9. Comprobación real

### Latencia por jugada

`select_move` con `resnet6x64` (531.028 parámetros, pesos aleatorios), lote de 1, 200 posiciones de
partidas aleatorias (10 a 80 medias jugadas, las mismas en todas las pasadas), tras 20 de
calentamiento. Windows 11, Intel Core Ultra 9 275HX, RTX 5080 Laptop, PyTorch 2.16.0+cu132,
Python 3.13.17. Tres pasadas; rango de las medianas y de los percentiles 95:

| Dispositivo | Hilos de PyTorch | Mediana | p95 |
|---|---|---|---|
| CUDA | 24 (por defecto) | 2,0 a 2,6 ms | 2,8 a 3,5 ms |
| CPU | 8 | 1,3 a 1,4 ms | 2,1 a 2,3 ms |
| CPU | 1 | 1,9 a 2,3 ms | 2,1 a 3,2 ms |
| CPU | 24 (por defecto) | 16 a 39 ms | 64 a 92 ms |

- **Con el número de hilos por defecto, la CPU es de 10 a 30 veces más lenta y muy irregular** en este
  equipo. No se ha investigado la causa (es un procesador con núcleos de dos tipos). El código no fija
  los hilos: queda por decidir.
- Con una red tan pequeña y lotes de 1, CUDA no gana a la CPU. No dice nada de lotes grandes ni de
  redes mayores.
- No era una máquina aislada: había otras sesiones de trabajo abiertas.

- Arena (`configs/arena/network_vs_random.yaml`, 5 pares, `resnet6x64` con pesos aleatorios, CUDA):
  10 partidas legales de principio a fin, sin jugadas ilegales ni errores. Resultado no informativo
  (10 tablas): la red no está entrenada y no se cita en el README.
- `fastchess`: **no está configurado en esta máquina**, así que no se lanzó una partida real. Se
  comprobó la línea de comandos con `--dry-run`, y el motor como proceso UCI con `python-chess`
  (`tests/network_player/test_network_integration.py`).

## 10. Qué no está comprobado ni dicho

- **MPS real**: no hay Mac en esta sesión. El código no tiene ramas por dispositivo, pero nada se ha
  ejecutado en MPS.
- **Fuerza**: ninguna afirmación. La red no está entrenada.
- **Reproducibilidad entre dispositivos**: con T=0 dos dispositivos pueden elegir distinta jugada si
  dos logits difieren menos que el error numérico de `float32`. Para comparar partidas hay que fijar
  dispositivo.
- La latencia es la de `select_move` aislado; no incluye el arranque del proceso UCI (importar PyTorch
  y cargar el checkpoint), que `fastchess` paga en cada partida si reinicia el motor.
