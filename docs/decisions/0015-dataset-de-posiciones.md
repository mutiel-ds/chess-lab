# 0015 — Dataset de posiciones: formato en disco, identidad, particiones y dataloader

- Fecha: 2026-12-22 (§4 selección de partidas y §7 con el train completo: 2026-12-23)
- Estado: aceptada (2026-12-23)
- Relacionada: 0002; 0011 §2–§7; 0012 §2; 0013 §6; `SPEC.md` §4 y §5.1

Implementa lo decidido en 0011 (disco local con `.npy` mapeados, planos de `encode_board` empaquetados,
identidad orientada, vista *novel*, duplicados contados y no tratados). Lo que sigue son las decisiones
nuevas que hubo que tomar al escribirlo; las que se sometieron a visto bueno están en §9.

## 1. Formato en disco

- **Decisión**: un directorio por partición, `<data>/processed/<nombre>/`, con un `.npy` por columna y un
  `manifest.json` que se escribe el último. Una fila por posición (la posición **antes** de jugar la jugada),
  en orden de partida y de jugada.

  | Columna | Tipo | Bytes | Contenido |
  |---|---|---|---|
  | `planes` | `uint8 [136]` | 136 | los 17 planos binarios (12 piezas, 4 enroques, captura al paso), con `np.packbits` |
  | `halfmove` | `uint8` | 1 | reloj de 50 jugadas, saturado en 100 |
  | `repetition` | `uint8` | 1 | 0, 1 o 2: veces que apareció antes (planos 18 y 19) |
  | `move_index` | `int16` | 2 | índice de la jugada jugada |
  | `legal_offsets`, `legal_indices` | `int64`, `int16` | 8 + 2·(legales) | lista de índices legales, longitud variable |
  | `eval_kind`, `eval_value` | `uint8`, `int32` | 5 | ver §2 |
  | `result` | `int8` | 1 | `1`, `0`, `-1` desde las blancas |
  | `time_forfeit` | `bool` | 1 | la partida acabó por tiempo (§2) |
  | `white_to_move` | `bool` | 1 | bando que mueve |
  | `hash` | `uint64` | 8 | identidad de la posición (§3) |
  | `game`, `ply` | `int32`, `int16` | 6 | partida (índice en el manifiesto) y jugadas anteriores |
  | `train_count` | `uint32` | 4 | repeticiones en train (§5) |

- **Medido**: 234 bytes por posición (233 en la muestra de 1.000 partidas, antes de `time_forfeit`). Los
  planos son el 58 % y las jugadas legales el 26 % (30,2 de media). El train completo (7,6 M de posiciones) ocupa 1,79 GB.
- **Los planos salen de `encode_board`**, no de una segunda implementación; `pack_planes` falla si recibe
  algo que no cabe (plano no binario, reloj que no es `min(c/100, 1)`, repetición 2 sin repetición 1).
  El plano de 50 jugadas se guarda como entero 0–100 y se reconstruye con una tabla `float32(min(c/100, 1))`
  calculada igual que el encoder (división en `float64`, luego a `float32`): coincide bit a bit para los 256
  valores posibles. Es la parte fácil de olvidar: 0,33 no es exacto en `float32`.
- **Alternativa no tomada**: 12 *bitboards* de 64 bits + 4 bits de enroque + casilla de captura al paso
  son unos 98 bytes en vez de 136 (−28 % del tamaño total) y no necesitan `unpackbits`. Se descartó para
  seguir el encargo (17 planos empaquetados) y porque así lo guardado es literalmente la salida del
  encoder; es un cambio de formato pequeño si el tamaño llega a importar.
- **Construcción en fragmentos**: cada columna se añade a un fichero crudo conforme llegan partidas
  (`chunk_positions`, 262.144 por defecto) y al final se convierte a `.npy` por bloques. La memoria no
  depende del tamaño del dataset. El resultado no depende del tamaño del fragmento ni del número de
  procesos (hay un test que compara los ficheros byte a byte).
- **Escritura atómica**: todo se escribe en `<nombre>.part/` y se renombra al terminar, con el manifiesto
  dentro y escrito el último. Una ejecución interrumpida (también con Ctrl-C) borra el `.part` y no deja
  nada que parezca completo. Sin `--force`, no se sustituye un dataset existente.
- **Manifiesto** (`format_version: 2`): nombre, partición, origen (`file`, bytes y SHA-256 del `.pgn.zst`
  de partidas, sin rutas locales), recuento de partidas y posiciones, posiciones sin evaluación,
  partidas acabadas por tiempo (`time_forfeit_games`), identificadores de partida, y por columna fichero, tipo, forma y bytes. En train, también los duplicados
  (posiciones distintas y repetición máxima); en val y test con referencia, la referencia (§5).
- **Versión 2**: al añadir `time_forfeit` se sube `format_version`, y un dataset de la versión 1 no se abre:
  hay que reconstruirlo. La alternativa (aceptarlo y tratar la columna como opcional) dejaría que un
  entrenamiento que pondera por ella funcionase en silencio sin ponderar nada.

## 2. Datos en bruto del objetivo y alineación de la evaluación

- **Decisión**: se guardan los datos tal como salen del PGN, **desde las blancas**, sin mezclar:
  `eval_kind` (0 ninguna, 1 centipeones, 2 mate), `eval_value` (centipeones, o jugadas hasta el mate con el
  signo del bando que da mate) y `result`. Cambiar λ, `a` o `b` no obliga a reprocesar.
- **Por qué un tipo explícito**: un `eval_value` sin tipo obligaría a un valor mágico para «sin evaluación»
  o «mate»; con `eval_kind`, el valor de una posición sin evaluación es 0 y nunca se interpreta.
- **Desfase** (0012 §2): la evaluación de la posición `n` está en el comentario de la jugada `n − 1`; la de
  la posición 0 no existe. No se cambia el signo según el bando que mueve: eso es cosa del `TargetBuilder`,
  que sabe `white_to_move`. El comentario de la última jugada no corresponde a ninguna posición guardada.
  Hay un test con una partida escrita a mano (`0.30`, `0.25`, `-0.10`, `#3`, `#-2`).
- **Medido**: en la muestra, 1.003 de 75.496 posiciones no tienen evaluación (las 1.000 iniciales y 3 más).
- **Partidas perdidas por tiempo** (decidido 2026-12-23; 0013 §3 lo dejaba para este paso): la columna
  `time_forfeit` es verdadera en todas las posiciones de una partida con `Termination "Time forfeit"`,
  también en las tablas por tiempo (`result` las distingue). **No se filtra ni se pondera**: se decidirá al
  entrenar. Medido en las 100.000 partidas de train: 19.510 acaban por tiempo (19,5 %). Al revisar la PR se
  midió además que en el 17,5 % de ellas la última evaluación daba al ganador 1,5 peones o más por detrás,
  frente al 0,2 % en las que acaban de forma normal: en esas, `result` dice poco de la posición.

## 3. Identidad de posición

- **Decisión**: el hash de 64 bits de los 17 planos binarios (136 bytes) del encoder, ya orientados: las
  piezas propias y rivales, los enroques y la captura al paso **legal**, sin reloj ni repetición (0011 §4).
  Se leen como 17 palabras de 64 bits en *little-endian* y se pliegan con `h = splitmix64(h ^ palabra)`,
  empezando en 0. Es la definición que el test reimplementa en Python puro.
- **Por qué no `hash()`**: cambia entre procesos. Tampoco `hashlib` por posición: no se puede vectorizar y el
  cálculo de *novel* sobre millones de filas sería lento. `splitmix64` en `numpy` hace el lote entero y da
  lo mismo en cualquier sistema (hay valores fijados en los tests, que el CI comprueba en Linux, macOS y
  Windows).
- **Colisiones**: con 7,5 M de posiciones y 64 bits, la probabilidad de alguna colisión es del orden de
  10⁻⁶. Una colisión solo cambiaría un recuento o una marca *novel*, no los datos.
- **Si cambia el encoder** (orden de planos, por ejemplo), cambia la identidad: hay que reconstruir los
  datasets. El `format_version` no lo detecta por sí solo; un cambio del encoder implica subirlo.
- Una posición y su espejo con los colores cambiados tienen la misma identidad (test con `Board.mirror()`
  y con partidas que transponen a posiciones espejo).

## 4. Particiones

- **Decisión**: la partición (`train`, `val`, `test`) la declara la configuración y queda en el manifiesto.
  `check_disjoint` compara los identificadores de partida de los manifiestos y **falla** con el
  identificador y los dos datasets si una partida está en dos. Dentro de un mismo fichero, una partida
  repetida también es un error al construir.
- **Antes de sustituir nada**: `build_dataset(..., disjoint_from=...)` hace la comprobación sobre el dataset
  recién escrito en `.part/`, antes de renombrarlo. Si hay fuga, se borra el nuevo y **el anterior se
  conserva** (también con `--force`); el script sale con código 1. Prefiero que no quede un dataset con fuga
  a mano a que alguien lo use sin leer el aviso.
- **Test protegido**: `open_dataset` lanza `TestPartitionLockedError` salvo con `allow_test=True`. Construir
  la partición test o marcarle la referencia no la abre (solo lee `hash.npy` y los manifiestos). Es una
  barrera contra el descuido, no contra quien edite el manifiesto.

### Qué partidas entran en validación y test

- **Decidido por el usuario «de momento» (2026-12-23)**: 5.000 partidas cada uno, tomando **1 de cada 8**
  (`every: 8`, `max_games: 5000`) de una reserva de 40.000 (`lichess_2026-10_pool`, `lichess_2026-11_pool`).
- **Cómo**: las partidas 1.ª, 9.ª, 17.ª… en el orden del fichero, hasta 5.000. Las no elegidas solo se
  separan, no se interpretan, y la lectura para al llegar al máximo. Es determinista y no usa semilla.
- **Por qué**: las primeras 5.000 partidas de un mes salen de sus primeras horas (0011 §1); así se reparten
  por todo el tramo de la reserva. Sigue siendo el principio del mes, no el mes entero.
- **Manifiesto**: `selection = {every, max_games}` y `game_ids` con las elegidas.
- **Alternativa**: muestreo aleatorio con semilla. Igual de válido, pero necesita conocer el total antes o
  una pasada más; con partidas en orden de fecha, el salto fijo ya las reparte.
- Train toma todas las partidas (`every: 1`, sin máximo).

## 5. Vista *novel* y repeticiones en train

- **Decisión**: un solo fichero, `train_count.npy`: cuántas veces aparece la identidad de cada posición
  en un train. En el train son sus propias repeticiones (cuenta la propia fila: mínimo 1); en val y test, las
  del **train de referencia**. *Novel* es `train_count == 0` y se calcula al leer (`novel` en el lote, solo
  en val y test). No se guarda aparte porque sería un dato derivado que podría desincronizarse.
- **Referencia registrada**: val y test guardan `reference = {nombre, SHA-256 de las partidas del train,
  posiciones}`. `set_reference` permite cambiarla sin reconstruir (reescribe `train_count.npy` y el
  manifiesto, de forma atómica). Solo un train puede ser referencia.
- **Sin tratamiento** (0011 §6): los duplicados siguen en train; solo se cuentan. En la muestra: 68.364
  posiciones distintas de 75.496 (el 9 % son repetidas) y la posición inicial aparece 1.000 veces.

## 6. Dataloader

- **Lotes por índices**: `BatchLoader` usa `torch.utils.data.DataLoader` con `batch_size=None` y un
  *sampler* que devuelve el array de índices de cada lote; el trabajador lee cada columna con una indexación
  y desempaqueta. Nunca posición a posición. Los índices de un lote se leen en orden de disco.
- **Contenido del lote**: `planes` (`float32 [B,20,8,8]`), `legal_mask` (`bool [B,4168]`), `move_index`,
  `eval_kind`, `eval_value`, `result`, `white_to_move`, `index` (posición en el dataset) y, si hay
  referencia, `train_count` y (val/test) `novel`.
- **Barajado**: permutación global con `numpy.random.default_rng([seed, época])`: reproducible, distinta en
  cada época y independiente del número de trabajadores. `set_epoch(época, start_batch)` reanuda en un punto
  de la época sin repetir ni saltar posiciones.
- **Máximo por partida** (0011 §7): `max_per_game` elige al azar hasta ese número de posiciones de cada
  partida con `default_rng([seed, época o 0])`. **Se aplica al leer, no al construir**: el dataset guarda
  todas las posiciones y se puede probar 5, 10 o todas sin reprocesar. Por defecto el subconjunto es fijo
  para toda la ejecución; con `resample_each_epoch` se vuelve a elegir cada época (se ven más posiciones
  distintas en total, con épocas más cortas).
- **`spawn` siempre**: los trabajadores se crean con `spawn` (el único método de Windows y macOS); el
  dataset se serializa como ruta + manifiesto y cada proceso mapea los ficheros. Se mantienen vivos entre
  épocas (`persistent_workers`): arrancar un proceso cuesta unos segundos porque importa torch y
  python-chess. Hay tests con 0 y con 2 trabajadores que comparan los lotes bit a bit.
- **Desempaquetar en el dispositivo** (`unpack_on="device"`): se mueven los 136 bytes de planos y las
  listas de índices legales, y los planos `float32` y la máscara se construyen en la GPU. La tabla del reloj
  evita `float64` (MPS no lo soporta). Mueve unas 40 veces menos bytes por posición (≈220 frente a ≈9.300).

## 7. Medidas (datos reales; Windows 11, RTX 5080, 24 hilos, 64 GB)

- **Construcción del train completo** (100.000 partidas, 7.638.964 posiciones), 8 procesos: **127 s**
  (101 s en la ejecución anterior, sin `time_forfeit`), 1.788 MB, pico de memoria del proceso principal 2,15 GB (incluye las páginas de los ficheros mapeados).
- **Validación** (5.000 partidas, 1 de cada 8 de la reserva de octubre): 386.875 posiciones, 90 MB, 8 s; 1.030 partidas acaban
  por tiempo.
- **Muestra de 1.000 partidas** (75.496 posiciones): 8,9 s con 1 proceso, 3,1 s con 4 y 2,4 s con 12. Con 1
  proceso el perfil (`cProfile`) reparte: generar y numerar las jugadas legales ~37 %, `encode_board` ~29 %,
  leer el PGN ~14 %, leer `[%eval]` ~12 %. No hay un cuello de botella único que optimizar.
- **Posiciones sin evaluación**: 100.047 de 7,6 M en train (las 100.000 iniciales y 47 más).
- **Duplicados en train**: 6.308.344 posiciones distintas de 7.638.964 (el 17 % son repeticiones); la inicial
  aparece 100.000 veces.
- **Vista *novel*** de la validación contra el train completo: **81,9 %** de las posiciones. Por jugadas
  previas (*plies*): 0–9, 5,4 %; 10–19, 59,5 %; 20–29, 96,3 %; 30 o más, 99,6 %.
- **Dataloader**, lotes de 1.024, 5 épocas con el dataset ya en caché de disco (tamaño pequeño, 75.496 posiciones):

  | Dispositivo | Desempaquetado | Trabajadores | Posiciones/s (épocas 2–5) |
  |---|---|---|---|
  | CPU | trabajador | 0 | 780.000–925.000 |
  | CPU | trabajador | 2 / 4 | 330.000–360.000 / 520.000–610.000 |
  | CPU | dispositivo | 0 / 2 / 4 | 880.000–960.000 / 570.000–660.000 / 640.000–680.000 |
  | CUDA | trabajador | 0 | 610.000–670.000 |
  | CUDA | trabajador | 2 / 4 | 175.000–190.000 / 185.000–190.000 |
  | CUDA | dispositivo | 0 / 2 / 4 | 610.000–680.000 / 650.000–710.000 / 590.000–670.000 |

  La primera época con trabajadores es de 6.000–15.000 posiciones/s por el arranque.
- **A escala** (train completo, 7,6 M de posiciones, CUDA, lotes de 1.024, 3 épocas, posiciones/s):

  | Trabajadores | Desempaquetado | Época 1 | Épocas 2–3 |
  |---|---|---|---|
  | 0 | trabajador | 730.000 | 655.000–690.000 |
  | 0 | dispositivo | 731.000 | 744.000–745.000 |
  | 4 | trabajador | 155.000 | 192.000 |
  | 4 | dispositivo | 205.000 | 987.000–994.000 |

  Preparar una época (`set_epoch`) cuesta 0,32 s, o 1,9 s con `max_per_game=10`. Es una sola ejecución por
  configuración: otra, con el train parcial, dio cifras entre un 25 % y un 40 % más bajas.
- **Lectura**: con el dataset en caché, un solo proceso lee 650.000–900.000 posiciones/s, más de lo que
  previsiblemente consumirá el entrenamiento de una ResNet pequeña. Con `float32` entre procesos los
  trabajadores **empeoran** (copiar cuesta más que desempaquetar). Con `unpack_on="device"`, 4 trabajadores
  ganan alrededor de un 33 % a partir de la segunda época en esta ejecución (15 % en la del parcial), y
  pierden en la primera por el arranque. **Recomendación provisional: `num_workers=0`, con
  `unpack_on="device"` en CUDA**, y volver a medir con el bucle de entrenamiento real. El dataset (1,8 GB)
  cabe en la caché del sistema con 64 GB; en un equipo con poca RAM, o con un dataset mayor que la RAM, la
  lectura aleatoria del disco sí podría limitar.

## 8. Lo que no está comprobado

- El test de noviembre no se ha procesado ni mirado.
- El comportamiento con la caché fría del disco y en macOS (solo se ha ejecutado en Windows; el CI cubre
  Linux y macOS con los tests, pero sin medir).
- El efecto del dataloader sobre el ritmo real de entrenamiento: aún no hay bucle de entrenamiento.
- Las medidas del dataloader son anteriores a `time_forfeit` (1 byte más por posición); no se repitieron.

## 9. Aprobado por el usuario (2026-12-23)

1. **Un valor + un tipo** para la evaluación (`eval_kind`, `eval_value`), en vez de dos columnas (centipeones y
   mate) o valores mágicos.
2. **Todas las posiciones al construir, tope por partida al leer.** El dataset pesa unos 1,8 GB en vez de
   menos; a cambio no hay que reprocesar para probar otro tope.
3. **Identidad = hash `splitmix64` de los 136 bytes de planos**, y no se reutiliza entre versiones del encoder.
4. **136 bytes de planos** (no 98 con *bitboards*).
5. **Borrar el dataset recién creado si hay fuga entre particiones**, conservando el anterior.
6. **`num_workers=0` por defecto** en el entrenamiento, según las medidas de §7.
   En CUDA, `unpack_on="device"`.
7. **`Termination`**: se guarda como `time_forfeit` (§2), sin filtrar ni ponderar.
8. **`iter_games` no se usa en la construcción**: se separa el texto de cada partida (`split_games`) en el
   proceso principal y se interpreta en los trabajadores, con la misma comprobación (`PgnError` ante errores).
   Así se puede paralelizar; el comportamiento ante partidas ilegales es el mismo.
