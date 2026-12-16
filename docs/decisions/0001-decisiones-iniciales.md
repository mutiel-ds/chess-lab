# 0001 — Decisiones iniciales

- Fecha: 2026-12-16
- Estado: aceptada
- Fuente: `SPEC.md` y `CLAUDE.md` del repo. Si esta nota y `SPEC.md` discrepan, manda `SPEC.md`.
- Nota: las decisiones son las del spec; varias "Alternativas" y "Por qué" las redactó Claude y están **pendientes de revisión del autor** para que reflejen su razonamiento real.

Recoge las decisiones tomadas antes de escribir código, para no tener que reconstruirlas desde la conversación. Cada decisión que cambie alguna de estas lleva su propia nota y referencia a esta.

## 1. Paradigma principal: red policy+value con MCTS (tipo AlphaZero/Leela)

- **Decisión**: paradigma B como línea principal, en PyTorch.
- **Alternativas**: A) alfa-beta + NNUE; C) modelo del mundo sin reglas (MuZero/Dreamer); D) arquitectura nueva.
- **Por qué**: es el que más enseña sobre aprendizaje (red, objetivos, búsqueda guiada, self-play) y cabe en una GPU de portátil con redes pequeñas. A, C y D quedan como experimentos posteriores, siempre comparados a igualdad de cómputo, datos y tiempo por jugada.

## 2. Stack y portabilidad

- **Decisión**: Python + PyTorch + `python-chess` (reglas, FEN/PGN, UCI); `uv`, `ruff`, `pytest`; CI en GitHub Actions sobre Linux, macOS y Windows. W&B para métricas, Hugging Face Hub para datos y pesos; nada de eso en Git.
- **Requisito**: todo (desarrollo, tests y entrenamiento) funciona en Mac mini (MPS) y en Windows nativo (CUDA). WSL2 nunca es requisito. `pathlib`, scripts en Python o tareas de `uv`, binarios externos (Stockfish, `fastchess`) por configuración, código agnóstico al dispositivo (sin `.cuda()` directo), checkpoints independientes del dispositivo.
- **Alternativas**: entorno solo Linux/WSL2; generación de jugadas propia desde el principio.
- **Por qué**: dos máquinas reales de trabajo con SO distinto; `python-chess` evita reescribir reglas que no son el objeto de aprendizaje. Rust/C++ (vía PyO3) solo si el profiling lo justifica.

## 3. Licencia GPL-3.0

- **Decisión**: GPL-3.0.
- **Por qué**: `python-chess` es GPL-3.0; el proyecto la hereda.

## 4. Arquitectura por contratos intercambiables

- **Decisión**: piezas `Encoder`, `Backbone`, `PolicyHead`, `ValueHead`, `TargetBuilder`, `Search`, cada una con contrato fijo y elegida por YAML en `configs/`. Todo `Backbone` devuelve `[B, 64, d]` (un vector por casilla).
- **Alternativas**: modelo monolítico; backbones con salida libre.
- **Por qué**: permite ablaciones limpias (cambiar ResNet por transformer sin tocar cabezas ni búsqueda), que es el núcleo del valor como portfolio.

## 5. Encoder: 20 planos, sin historial, orientado desde quien mueve

- **Decisión**: tensor `[B, 20, 8, 8]`: 12 planos de piezas, 4 de derechos de enroque, 1 de captura al paso (un 1 en la casilla), 1 de regla de 50 (constante normalizada), repetición en planos constantes. Los planos globales repiten el valor en las 64 casillas. El tablero se presenta siempre desde el punto de vista del bando que mueve.
- **Alternativas**: historial de 8 posiciones (AlphaZero); 112 planos (Leela).
- **Por qué**: más barato y suficiente para empezar; el historial se puede añadir como ablación.
- **Repetición**: 12+4+1+1 = 18, así que se usan **2 planos de repetición** (la posición ya apareció 1 vez / 2 o más veces) para llegar a 20. Con uno solo la red no distingue "repetir otra vez es tablas" de "aún queda margen".
- **Salida**: `numpy.float32` `[20, 8, 8]`; torch entra en el hito 2 (ver 0002).

## 6. Cabezas: policy origen-destino y value WDL

- **Decisión**: policy de 64×64 logits origen-destino (subpromociones aparte); value de 3 clases (victoria, tablas, derrota). Las jugadas ilegales se enmascaran antes del softmax.
- **Alternativas**: codificación 8×8×73 de AlphaZero; value escalar en [-1, 1].
- **Por qué**: origen-destino encaja con la salida por casilla `[B, 64, d]`; WDL distingue tablas de igualdad incierta y se calibra mejor.
- **Subpromociones**: propuesta en 0002.

## 7. Objetivos de entrenamiento y datos

- **Decisión**: arranque supervisado con partidas de Lichess anotadas con `[%eval]` (ambos > 2000 Elo, sin bullet; ~100.000 partidas). Policy = jugada humana. Value = `λ·eval_stockfish(WDL) + (1−λ)·resultado`, λ = 0,5. Después, self-play desde la red supervisada y, como hito aparte, desde cero.
- **Sin recompensas manuales por material** en ningún objetivo de entrenamiento. (El alfa-beta por material del hito 1 es solo un rival de referencia, no una señal de entrenamiento.)
- **Por qué**: supervisado da una red usable pronto y barata; la comparación con RL puro es en sí un resultado.

## 8. Particiones y fugas

- **Decisión**: train / val / test separados por partida y por mes, nunca por posición. Test solo al cerrar cada hito. Validación y test con dos vistas (natural y *novel*) reportadas juntas. Tratamiento de duplicados en train configurable por experimento.
- **Por qué**: las posiciones se repiten muchísimo; sin esto la validación mide memoria.

## 9. Evaluación

- **Decisión**: offline (top-1, log-loss del value, puzzles), partidas cortas contra una escalera fija (aleatorio → alfa-beta por material → versiones propias → Stockfish con `UCI_Elo` → bot en Lichess) y SPRT con `fastchess` para sustituir versión. Aperturas variadas con colores cambiados; modos de igual simulaciones o igual tiempo.
- **Regla**: ningún "mejora" sin número de partidas, rival, control y intervalo de confianza.

## 10. Forma de trabajar

- **Núcleo** (lo escribe el autor, Claude tutoriza y revisa): encoder y máscara de jugadas, `TargetBuilder` y loss, PUCT/MCTS, bucle de self-play.
- **Estructura** (Claude escribe, el autor revisa): backbone y cabezas, dataset, arena y wrappers de `fastchess`.
- **Andamiaje** (Claude): repo, CI, configs, scripts, README.
- **Por qué**: el objetivo principal es aprender; el andamiaje no aporta aprendizaje y se delega.

## Decisiones abiertas (heredadas de `SPEC.md` §10)

- Subpromociones: propuesta en 0002.
- Tratamiento de duplicados en train (opción a, b o c).
- Presupuesto máximo de nube.
- Umbrales de Elo por hito.
- Organización del repo. (Nombre decidido: repo `chess-lab`, paquete `chess_engine`.)
