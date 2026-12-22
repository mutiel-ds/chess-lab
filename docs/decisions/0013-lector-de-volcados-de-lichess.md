# 0013 — Lector en streaming de los volcados de Lichess

- Fecha: 2026-12-20
- Estado: **propuesta**. Los meses, los cupos y la lectura en streaming ya están aceptados en 0011 §1.
  Lo demás (en especial §3, §4 y §5) espera el visto bueno del autor.
- Relacionada: 0004; 0011 §1; `SPEC.md` §3, §5 y §8

## 1. Lectura: streaming, reanudación y fin de fichero

- **Decisión**: `fetch_games` descomprime el `.pgn.zst` según llega (`zstandard` con
  `read_across_frames=True`) y para en cuanto tiene el cupo. El origen es un fichero local o una URL
  `http(s)`.
- **Varios frames**: se pasa `read_across_frames=True`, como pide la documentación de `zstandard` para
  volcados con frames concatenados. Hay tests con ficheros de tres frames. Con `zstandard` 0.26.0 **no he
  conseguido reproducir** la parada en el primer frame ni siquiera con `read_across_frames=False` (cada
  `read` devuelve un frame y el siguiente continúa), así que ese parámetro es hoy un seguro explícito
  que ningún test puede distinguir; no se quita por si otra versión o plataforma se comporta distinto.
- **Cortes de red**: `HttpStream` se reconecta con `Range: bytes=<siguiente>-` y compara el `ETag` con
  el de la primera respuesta (o `Last-Modified`, si no hay `ETag`). Si cambia, error
  (`SourceChangedError`): empalmar dos versiones de un fichero daría un `.zst` corrupto o, peor, partidas
  mezcladas. Si el servidor no respeta `Range`, también es un error.
- **Reintentos**: máximo 5 *sin progreso*; cada byte recibido devuelve el presupuesto. Espera
  1, 2, 4... s (tope 30 s). Al agotarlos, el error dice la URL, el byte y el tamaño. Se reintentan los
  fallos de conexión, 429 y 5xx; el resto de 4xx falla de inmediato.
- **Fin real o corte**: Python devuelve un cuerpo `Content-Length` cortado como un final normal, sin
  error. Por eso el fin solo se acepta cuando han llegado todos los bytes anunciados; si no, se
  reconecta. Si el servidor no anuncia tamaño no se puede distinguir (no es el caso de Lichess).
- **Fichero local truncado**: `zstandard` también termina en silencio un frame cortado. El lector
  comprueba que la **última** partida acaba en un resultado; si no, `TruncatedDumpError`. No detecta un
  corte justo entre dos partidas (el `.zst` publicado trae un SHA-256 que no se puede contrastar en una
  lectura parcial; 0011 §1).
- **Cliente**: `urllib` de la biblioteca estándar (sin dependencia nueva), con `User-Agent`
  `chess-lab-fetch/0.1`: sin nombre ni correo.

## 2. Filtros

Se aplican al texto de las cabeceras. Solo las partidas elegidas se escriben y solo `read_game` de
`python-chess` (en `iter_games`) construye partidas. Cada partida descartada se cuenta en el **primer**
motivo que falla, en este orden, y el manifiesto los lista todos (con 0 si no ocurren):

| Motivo | Descarta |
|---|---|
| `not_standard` | `Variant` distinta de `Standard`, o con `FEN` / `SetUp "1"` |
| `no_site` | `Site` que no es `https://lichess.org/<id>` |
| `elo_missing` | `WhiteElo` o `BlackElo` ausente, `?` o no numérico |
| `elo_too_low` | alguno de los dos ≤ 2000 (estrictamente mayores) |
| `bot` | `WhiteTitle` o `BlackTitle` en `exclude_titles` (por defecto `BOT`) |
| `time_control_unknown` | `TimeControl` ausente o ilegible (`?`) |
| `bullet` | `base + 40·incremento` < 180 s |
| `correspondence` | `TimeControl` `-`, solo si se configura `drop` |
| `result` | resultado distinto de `1-0`, `0-1`, `1/2-1/2` |
| `termination` | `Termination` en `exclude_terminations` |
| `no_eval` | sin ningún `[%eval` en la jugada |

- **Velocidad con `TimeControl`, no con `Event`**: es la definición de Lichess (`base + 40·incremento`;
  menos de 180 s es bullet o más rápido) y no depende de un texto que puede cambiar. `60+3` son 180 s y
  se queda; `60+2`, 140 s, no.
- **`not_standard` y `no_site`** no estaban en el encargo. El volcado "standard" no debería traer
  variantes ni posiciones iniciales (`FEN`), pero el paso 5 reproduce cada partida desde la posición
  inicial; una partida desde otra posición fallaría o aprendería jugadas ilegales. Es un seguro barato.
  `no_site` evita partidas sin identificador en el manifiesto.
- **Los umbrales son configurables** (YAML, `filters:`); el manifiesto guarda los efectivos.

## 3. Propuestas sobre qué partidas excluir

- **Propuesta: excluir `BOT`**. La policy aprende jugadas humanas (`SPEC.md` §5); un bot de Lichess suele
  ser un motor, con otro estilo y, con `[%eval]`, a menudo más fuerte que el humano de 2000. Se puede
  quitar con `exclude_titles: []`.
- **Propuesta: excluir `Abandoned` y `Rules infraction`**. En una partida abandonada el resultado no dice
  nada de la posición (el rival se fue), y el value aprendería ruido. Una infracción de reglas (p. ej.
  uso de ayuda externa) no es juego humano limpio.
- **Derrotas por tiempo (`Time forfeit`): se conservan y se cuentan** (`selected_terminations` del
  manifiesto). Aquí el resultado sí depende del reloj y no de la posición: una posición ganadora puede
  acabar en derrota. Es ruido para el value, pero real; se mide antes de decidir si quitarlas
  (queda para el paso 5, que puede ponderarlas o filtrarlas con la cabecera `Termination`, que se
  conserva).

## 4. Correspondencia (`TimeControl "-"`)

- **Propuesta**: `correspondence: keep` por defecto, configurable (`drop`).
- **Por qué mantenerlas**: el criterio del autor es "sin bullet"; la correspondencia es lo contrario de
  bullet y se queda con más tiempo para pensar. Quitarla añadiría un criterio no pedido.
- **Contra**: se puede consultar el explorador de aperturas y los finales; las partidas no llevan
  `[%clk]` útil y la velocidad real no es comparable. Con Elo > 2000 y `[%eval]` deben ser muy pocas.
- **Cómo decidir con datos**: el manifiesto cuenta `selected_correspondence`. Si el número no es
  despreciable, se cambia a `drop` sin volver a descargar nada (se relee el mismo origen).

## 5. Cupo, salida y reproducibilidad

- **Cupo**: se para al elegir la partida N, sin leer más. Si el fichero acaba antes, el manifiesto dice
  `"status": "incomplete"` con una nota, el script imprime `INCOMPLETE` y sale con código 2.
- **Salida**: `<data>/raw/<nombre>.pgn.zst` (frame zstd nivel 10 con *checksum*) y
  `<nombre>.manifest.json`. Las partidas se guardan con su texto original, con `[%eval]` y `[%clk]`.
- **Manifiesto** (`format_version: 1`): origen, `ETag`, tamaño y bytes comprimidos leídos; filtros,
  cupo, partidas examinadas y elegidas, descartes por motivo, terminaciones y resultados de las
  elegidas, partidas de correspondencia elegidas, identificadores de partida y el SHA-256 del `.pgn.zst`
  de salida.
- **Escritura atómica**: primero ficheros `.part`; al terminar se borra el manifiesto anterior, se
  renombra el PGN y, al final, el manifiesto. El manifiesto es la marca de "terminado": si el proceso
  muere antes, no existe. Un fallo borra los `.part` y no toca resultados anteriores.
- **Reproducibilidad**: mismo origen y misma configuración dan los mismos bytes (el manifiesto no lleva
  fechas ni rutas temporales), siempre que el origen no cambie (por eso el `ETag`). El orden es el del
  volcado, sin aleatoriedad.
- **Sin sobrescribir**: el script no pisa resultados existentes salvo con `--force`.

## 6. Lectura para el paso 5

- `iter_games(ruta)` devuelve `chess.pgn.Game`. `python-chess` **no falla** ante una jugada ilegal:
  anota el error en `game.errors` y devuelve la partida cortada en ese punto. Entrenar con partidas
  cortadas sesgaría el dataset sin avisar, así que `iter_games` lanza `PgnError` (con el id de la
  partida y el error) en cuanto `game.errors` no está vacío.
- Las comentarios `[%eval]` y `[%clk]` quedan en los nodos (`node.eval()`, `node.clock()`).

## 7. Directorio de datos

- **Decisión**: `CHESS_LAB_DATA_DIR`, o la clave `data_dir` de `configs/local.yaml`, o `data/` en la
  raíz del repositorio (`tools.resolve_data_dir`, mismo estilo que las rutas de binarios).
- **Por qué**: cada worktree de git tiene su propia raíz y su propio `data/`; una variable de entorno
  permite compartir una carpeta, o ponerla en otro disco, sin copiar 100 MB por rama.

## 8. Lo que no está comprobado

- **No se ha probado con un volcado real**: el autor aún no ha autorizado descargas. Los tests usan
  ficheros sintéticos y un servidor HTTP local con cortes inyectados.
- **Rendimiento sin medir**: leer las cabeceras línea a línea en Python puede limitar más que la red.
  Cuántas partidas hay que examinar para llegar a 100.000 y cuánto tarda se sabrá con el primer volcado
  real; si es lento, se mide con `cProfile` antes de optimizar (`CLAUDE.md`).
- **Sesgo de selección**: las partidas salen del principio de cada mes (0011 §1) y de las que tienen
  `[%eval]`, que no son una muestra aleatoria (`SPEC.md` §5.1).
