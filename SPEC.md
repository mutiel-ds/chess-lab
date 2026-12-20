# SPEC: motor de ajedrez con red neuronal + MCTS

Estado: borrador. Esta copia del repo es la fuente de verdad del spec. Las decisiones abiertas están al final; las tomadas, en `docs/decisions/`.

## 1. Objetivos

- Aprender de verdad cada pieza (no delegarlo todo en asistentes).
- Portfolio (GitHub, LinkedIn, Hugging Face): resultados reproducibles y ablaciones claras.
- Llegar lo más lejos posible con un presupuesto limitado (RTX 5080 Laptop 16 GB, nube solo si compensa).
- Proyecto personal a ratos: hitos pequeños, cada uno deja un motor que ya juega.

Meta medible (a refinar tras medir): Elo estimado contra una escalera fija de rivales, con presupuesto de cómputo declarado. No se pretende superar a Stockfish.

## 2. Paradigmas

| Opción | Descripción | Estado |
|---|---|---|
| **B** | Red (policy + value) + MCTS tipo AlphaZero/Leela, PyTorch | Principal |
| A | Alfa-beta + NNUE (posible Rust) | Más adelante |
| C | Modelo del mundo sin reglas (MuZero o Dreamer) como experimento: ¿cuánto se pierde? | Más adelante |
| D | Arquitectura novedosa/disruptiva que intente mejorar el SOTA a igualdad de cómputo | Más adelante |

Comparaciones siempre a igualdad de cómputo, datos y tiempo por jugada.

## 3. Stack

- Python, PyTorch, `python-chess` (reglas, FEN/PGN, UCI). MCTS y resto de piezas propias.
- `uv`, `ruff`, `mypy` (tipos, modo estricto), `pytest`, `mutmut` (mutation testing), GitHub Actions (Linux, macOS y Windows).
- W&B para experimentos; Hugging Face Hub para datasets procesados y pesos; GitHub para código y configs. Descargas en bruto de Lichess solo en local.
- `fastchess` (arena y SPRT), Stockfish (rival y referencia), `lichess-bot` (al final).
- Código agnóstico al dispositivo (`cuda`, `mps`, `cpu`) y a la plataforma: desarrollo, pruebas **y entrenamiento** deben poder ejecutarse indistintamente en el Mac mini (MPS) o en Windows nativo (CUDA). WSL2 es opcional y nunca un requisito.
- Portabilidad: `pathlib` para rutas, scripts en Python o tareas de `uv` (nada solo-bash), binarios externos (Stockfish, `fastchess`) localizados por configuración y no por ruta fija, y funciones sin soporte en MPS con alternativa en `cpu`. Los checkpoints se guardan en formato independiente del dispositivo.
- Rust/C++ solo si el profiling lo justifica (generación de jugadas y árbol, vía PyO3). La búsqueda se separa de la red con una interfaz clara.
- Licencia: GPL-3.0 (por `python-chess`).

## 4. Arquitectura (piezas intercambiables)

Cada pieza cumple un contrato fijo y se elige por YAML.

| Pieza | Recibe → devuelve | Propuesta inicial |
|---|---|---|
| `Encoder` | tablero → `numpy.float32` `[20, 8, 8]` (lote: `[B, 20, 8, 8]`); la conversión a tensor la hace el dataloader | 20 planos, sin historial, orientado desde quien mueve (espejo vertical) |
| `Backbone` | tensor → `[B, 64, d]` | ResNet pequeña (6 bloques, 64 filtros); luego transformer |
| `PolicyHead` | `[B, 64, d]` → logits `[B, 4168]` | origen-destino 64×64 + 72 índices de subpromoción (ver `docs/decisions/0002`) |
| `ValueHead` | `[B, 64, d]` → (victoria, tablas, derrota) | WDL de 3 clases |
| `TargetBuilder` | datos de partida → objetivos | `λ·eval_stockfish + (1−λ)·resultado`, λ=0,5 |
| `Search` | posición + red → jugada | sin búsqueda, MCTS (PUCT) |

Planos del encoder (20): 12 de piezas, 4 de enroque, 1 de captura al paso (un único 1 en la casilla), 1 regla de 50 (valor constante normalizado), 2 de repetición (constantes: la posición ya apareció 1 vez / 2 o más veces). Los planos globales repiten el mismo valor en las 64 casillas. Se enmascaran las jugadas ilegales antes del softmax.

Requisito clave: todo `Backbone` devuelve un vector por casilla `[B, 64, d]`, para que cabezas y búsqueda no cambien al sustituirlo.

Ejemplo de configuración:

```yaml
encoder: planes20
backbone: {name: resnet, blocks: 6, filters: 64}
policy_head: from_to
value_head: wdl
target: {name: mix, lambda: 0.5}
search: {name: mcts, simulations: 400, c_puct: 1.5}
```

## 5. Datos y entrenamiento

- Fuente: partidas de Lichess con anotaciones `[%eval]`. Filtro inicial: ambos jugadores > 2000 Elo, sin bullet.
- Policy: jugada humana (inicial); alternativa futura: mejor jugada de Stockfish.
- Value: mezcla de evaluación de Stockfish (convertida a WDL) y resultado real.
- Tamaño inicial: ~100.000 partidas (~8 M de posiciones); ampliar si la curva lo pide.
- Particiones y fugas (ver 5.1).
- Sin recompensas manuales por material.
- Self-play: arrancar desde la red supervisada; después, hito de self-play desde cero (RL puro) y comparar.
- Eficiencia en self-play, por orden: partidas en paralelo con evaluación por lotes; menos simulaciones (p. ej. Gumbel AlphaZero); redes pequeñas al inicio; Rust/C++ tras profiling; GPU alquilada para tandas largas.

### 5.1 Particiones, duplicados y fugas

Problema: las posiciones se repiten muchísimo (aperturas, finales simples). Quitarlas de validación sin más sesga la métrica hacia posiciones raras; dejarlas hace que validación mida memoria, no generalización. Además, la repetición también distorsiona el entrenamiento.

- **Tres particiones: train / val / test**, separadas **por partida y por mes** (nunca por posición). Val sirve para elegir hiperparámetros y parar el entrenamiento; **test se toca solo al cerrar cada hito**.
- **Identidad de posición**: hash de la posición orientada desde quien mueve (piezas propias y rivales, enroques, captura al paso legal), sin contadores de jugada. Una posición y su espejo con los colores cambiados son la misma, igual que para la red (ver `docs/decisions/0011`).
- **Dos vistas de validación y de test, siempre reportadas juntas:**
  - *Natural*: todas las posiciones, aperturas incluidas. Refleja la distribución real de juego.
  - *Novel*: solo posiciones que no aparecen en train (en comparaciones, un mismo train de referencia). Mide generalización.
  La brecha entre ambas indica cuánto hay de memoria.
- **Duplicados en train** (a decidir por experimento, configurable): (a) sin tratar; (b) agregar por posición, con policy = distribución de jugadas jugadas y value = media; (c) limitar el número de copias por posición o ponderar por la raíz de las repeticiones.
- **Puzzles de Lichess** como test complementario. Provienen de partidas de la base pública, así que se excluyen los que vienen de partidas de train.
- **Sesgo de selección**: solo una parte de las partidas tiene `[%eval]` y no es una muestra aleatoria. Se documenta como limitación.
- Durante el self-play la validación supervisada deja de ser la métrica principal; manda la arena (sección 6).

## 6. Evaluación

1. **Offline** (cada entrenamiento): top-1 de la policy, log-loss del value, puzzles de Lichess.
2. **Partidas cortas** (cada candidato): contra rivales de referencia.
3. **SPRT** (antes de sustituir versión): con `fastchess`. Primer umbral: detectar 20-30 Elo.

Condiciones: aperturas variadas, cada una con colores cambiados; dos modos (mismas simulaciones por jugada / mismo tiempo por jugada).

Escalera de rivales: aleatorio → alfa-beta con material → versiones propias → Stockfish con `UCI_Elo` limitado → (opcional) bot en Lichess.

Referencia de ruido (σ≈0,4/partida): ±54 Elo con 100 partidas, ±17 con 1.000, ±5 con 10.000. El README siempre indica contra quién y en qué condiciones se midió.

## 7. Estructura del repo

```
chess-lab/
├── configs/            # un YAML por experimento
├── src/chess_engine/
│   ├── encoding/       # posición → tensor, jugada → índice
│   ├── players/        # aleatorio, alfa-beta, red, MCTS
│   ├── models/         # backbones y cabezas
│   ├── targets/        # TargetBuilder
│   ├── data/           # PGN → dataset
│   ├── training/       # supervisado y self-play
│   └── eval/           # arena, SPRT, puzzles
├── scripts/
├── tests/
├── docs/decisions/     # una nota corta por decisión importante
├── SPEC.md
├── CLAUDE.md
└── README.md           # resultados y decisiones
```

## 8. Forma de trabajar

| Nivel | Quién | Piezas |
|---|---|---|
| Núcleo | Yo escribo; Claude Code tutoriza y revisa | Encoder y máscara de jugadas, `TargetBuilder` y loss, PUCT/MCTS, bucle de self-play |
| Estructura | Claude Code escribe; yo reviso | Backbone y cabezas, dataset/dataloader, arena y wrappers de `fastchess` |
| Andamiaje | Claude Code | Repo, CI, configs, scripts, README |

Tests obligatorios: round-trip del encoder, jugadas ilegales siempre enmascaradas, simetrías, partidas completas contra el jugador aleatorio.

**Desarrollo guiado por tests (TDD)**, para cualquier pieza y quien la implemente:

1. Claude escribe primero los tests (en Núcleo los escribe Claude y el autor los revisa; en Estructura y Andamiaje, la sesión que implementa). Van en un commit propio, antes de la implementación, y deben fallar.
2. Después se implementa hasta que pasan, sin debilitar los tests. Si un test estaba mal, se corrige en un commit aparte y se explica en el PR.
3. Los tests comprueban comportamiento y contratos, no detalles internos.

**Mutation testing con `mutmut`**: mide si los tests detectan cambios en el código. Se ejecuta en local (Linux, macOS y Windows; en Windows es más lento) y en CI. Cada PR que toca `src/` indica los mutantes supervivientes del código que cambia y, para cada uno, si se mata con un test nuevo o por qué es equivalente. El umbral mínimo de puntuación se fijará tras medir la línea base (ver `docs/decisions/0004`).

## 9. Hitos

1. **Base**: repo, CI, tablero, encoder, jugador aleatorio y alfa-beta, arena.
2. **Supervisado**: datos de Lichess, ResNet pequeña, evaluación offline.
3. **Búsqueda**: MCTS con la red y escalera de rivales.
4. **Self-play**: desde la red supervisada y desde cero.
5. **Transformer** con el mismo presupuesto; después A, C y D.

Primer entregable: hito 1 con CI en verde.

## 10. Decisiones abiertas

- Tratamiento de duplicados en train (opción a, b o c de 5.1), por experimento.
- Presupuesto máximo de nube (si lo hay).
- Umbrales de Elo objetivo por hito, tras medir velocidad real de la 5080.
- Organización del repo (cuenta personal o no). Nombre ya decidido: repo `chess-lab`, paquete `chess_engine`.