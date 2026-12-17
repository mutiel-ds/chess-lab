# 0003 — Contrato `Player` y bucle de partida

- Fecha: 2026-12-16
- Estado: aceptada (2026-12-16)
- Relacionada: `SPEC.md` §4, §6 y §9

## 1. `Player` es un `typing.Protocol`

- **Decisión**: `name`, `new_game()` y `select_move(board) -> chess.Move`, como tipo estructural.
- **Alternativa**: clase base abstracta (ABC).
- **Por qué**: alfa-beta, red, MCTS, un adaptador UCI o un stub de test cumplen el contrato sin
  heredar de nada, y no hay implementación común que compartir.
- **Coste**: sin un comprobador de tipos en CI, un método que falte solo se detecta al usarlo.
- **Pendiente**: los límites de tiempo o de simulaciones se añadirán más adelante.

## 2. Partida

- `play_game` entrega a cada jugador una copia del tablero (con su historial) y valida cada jugada.
  La copia cuesta O(jugadas) por turno; revisar solo si el profiling lo señala.
- Por defecto la partida acaba con `board.is_game_over()`: no se reclaman las tablas por triple
  repetición ni por 50 jugadas; actúan la quíntuple repetición y la regla de 75 jugadas. Con
  `claim_draws=True` sí se reclaman, como en `fastchess` (ver 0006 §5).
- `RandomPlayer.new_game()` no reinicia la semilla; si lo hiciera, todas las partidas de un match
  serían iguales.

## 3. Versión de Python

- **Decisión**: `requires-python = ">=3.13"`; CI con 3.13 y 3.14.
- **Por qué**: es la versión disponible en las máquinas del autor.
