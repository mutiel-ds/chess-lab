# 0007 — Adaptador UCI para cualquier `Player`

- Fecha: 2026-12-16
- Estado: aceptada (2026-12-17)
- Relacionada: 0003 (contrato `Player`); `SPEC.md` §3 y §6

## Contexto

`fastchess` y `lichess-bot` hablan UCI, y `python-chess` solo implementa el lado cliente. Con un
adaptador, cualquier `Player` se puede medir con `fastchess`, y eso permite además comprobar que la
arena en Python y `fastchess` dan los mismos resultados.

## Decisión

`UciAdapter(player, name, author).run(input_stream, output_stream)`, en
`src/chess_engine/uci/`, implementado a mano sobre `python-chess` (solo para reglas y FEN).

```
uv run python -m chess_engine.uci --player random --seed 1
```

Comandos: `uci`, `isready`, `ucinewgame`, `position`, `go`, `quit`. `stop`, `setoption`, `debug`,
las líneas vacías y los comandos desconocidos se ignoran.

### Errores: se responde `bestmove 0000`

Ocurre si el jugador lanza una excepción o devuelve una jugada ilegal, o si el último `position`
era inválido. Antes se envía un `info string` con la causa (en ASCII y en una sola línea).

- **Alternativa**: jugar una jugada legal cualquiera y seguir.
- **Por qué**: una jugada de repuesto convertiría un bug en partidas de aspecto normal y
  falsearía las mediciones. `0000` no es una jugada legal: el fallo aparece en el resultado y en el
  log. Coste: en `lichess-bot` se pierde la partida en curso.
- Un `position` rechazado no conserva el tablero anterior, para no contestar sobre una posición en
  la que la GUI ya no está.
- Una línea desconocida se descarta entera. El protocolo sugiere seguir leyendo el resto de la
  línea; ninguno de los clientes previstos lo necesita.

### Partida terminada

El contrato `Player` prohíbe llamar a `select_move` con `board.is_game_over()`. Sin jugadas legales
se responde `0000`; en tablas automáticas con jugadas disponibles (material insuficiente,
75 jugadas, quíntuple repetición) se responde la primera jugada legal sin consultar al jugador.

## Limitaciones

- La búsqueda es síncrona: mientras el jugador piensa no se lee la entrada, así que `isready`
  espera y `stop` no interrumpe nada.
- Se ignoran todos los límites de `go` (tiempo, profundidad, nodos).
- `go infinite` responde enseguida, cuando el protocolo pide esperar a `stop`. Los clientes
  previstos no lo usan para jugar.

Todo esto hay que revisarlo cuando llegue MCTS: necesitará leer la entrada en otro hilo y pasar los
límites al jugador (0003 §1, pendiente).

## Uso con `fastchess`

`cmd=` es el ejecutable de Python del entorno virtual (tras `uv sync`) y `args=` lanza el módulo.
Ejemplos desde la raíz del repo, con `fastchess` en el `PATH`. Las aperturas (`openings.pgn`) no
están en el repo: sin ellas los jugadores deterministas repiten partidas.

Windows (PowerShell):

```powershell
fastchess `
  -engine cmd=.venv/Scripts/python.exe args="-m chess_engine.uci --player random --seed 1" name=random1 `
  -engine cmd=.venv/Scripts/python.exe args="-m chess_engine.uci --player random --seed 2" name=random2 `
  -each tc=10+0.1 -rounds 50 -games 2 -repeat -openings file=openings.pgn format=pgn order=random
```

macOS y Linux:

```sh
fastchess \
  -engine cmd=.venv/bin/python args="-m chess_engine.uci --player random --seed 1" name=random1 \
  -engine cmd=.venv/bin/python args="-m chess_engine.uci --player random --seed 2" name=random2 \
  -each tc=10+0.1 -rounds 50 -games 2 -repeat -openings file=openings.pgn format=pgn order=random
```

Estos comandos no se ejecutaron tal cual. El uso real, con el motor en `scripts/fastchess_match.py` y
las aperturas EPD, está en [0008](0008-fastchess-y-calibracion.md).

`--seed` se fija al arrancar el proceso y `ucinewgame` no la reinicia (0003 §2). Si `fastchess`
reinicia el motor entre partidas, la secuencia vuelve a empezar.

## Pendiente

- Construir los jugadores con `players/registry.py` y añadir `alphabeta` cuando se mergee.
