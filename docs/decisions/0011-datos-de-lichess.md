# 0011 — Datos de Lichess: selección, almacenamiento e identidad de posición

- Fecha: 2026-12-20
- Estado: aceptada (2026-12-20), salvo §3, que está propuesta
- Relacionada: 0001 §7 y §8; 0002; `SPEC.md` §5 y §10

## 1. Meses y tamaños

- **Decisión**: train 2026-09, validación 2026-10 y test 2026-11, con 100.000, 5.000 y 5.000 partidas.
- **Alternativa**: meses antiguos (2017, unos 2 GB cada uno frente a unos 30 GB). Tienen menos partidas
  y análisis de versiones más viejas de Stockfish.
- **Lectura en streaming**: se lee el `.zst` por red y se para al completar el cupo. No hace falta bajar
  ni guardar los 30 GB.
- **Limitación**: las partidas van por orden de fecha, así que la muestra sale del principio de cada
  mes. También puede haber jugadores comunes a varias particiones.
- **Reproducibilidad**: se registran la URL, el `ETag`, los filtros y los identificadores de partida. Una
  lectura parcial no se puede contrastar con el SHA-256 publicado.

## 2. Formato procesado

- **Decisión**: fragmentos `.npy` compactos más un manifiesto JSON. Los planos se calculan con
  `encode_board` y se empaquetan en bits; las jugadas legales se guardan como lista de índices.
- **Alternativas**: tensores `float32` completos (unos 41 GB para 8 M de posiciones); Parquet, más fácil de
  inspeccionar pero más incómodo para el acceso aleatorio.
- **Por qué**: se estiman unos 2 GB para 8 M de posiciones (sin medir). Al empaquetar la salida del
  encoder no hay una segunda implementación que pueda desviarse de la primera.

## 3. Dónde viven los datos (propuesta)

- **Propuesta**: entrenar siempre desde el **disco local**, con los `.npy` mapeados en memoria
  (`numpy` con `mmap_mode="r"`), y guardar en Hugging Face Hub una copia versionada del dataset
  procesado para el Mac mini o una GPU alquilada.
- **Disco no es RAM**: con el mapeo en memoria, el sistema carga solo las páginas que se leen y las
  libera si falta memoria. El dataset puede ser mayor que la RAM.
- **Alternativa A, base de datos en la nube**: entrenar pide miles de posiciones al azar por segundo. La
  latencia de red dejaría la GPU esperando, con coste mensual y sin ventaja: no hay consultas que hacer.
- **Alternativa B, streaming desde el Hub**: funciona leyendo fragmentos en secuencia y mezclando en un
  búfer. La mezcla es peor y cada época depende de la red. Tiene sentido cuando el dataset no cabe en
  disco.
- **Cuándo revisarlo**: si el dataset procesado pasa de unos cientos de GB.

## 4. Identidad de posición: orientada

- **Decisión**: el hash se calcula sobre la posición **orientada** (desde quien mueve): piezas propias y
  rivales, enroques y captura al paso legal, sin contadores ni repetición.
- **Antes**: el spec usaba la posición con su turno.
- **Por qué**: una posición y su espejo con los colores cambiados producen exactamente la misma entrada
  (comprobado con `encode_board`). Con la identidad antigua, una estaría en train y la otra contaría como
  *novel*, que es una fuga.

## 5. Vista *novel* y puzzles

- *Novel* depende del train usado. Para comparar experimentos con distinto train, se calcula siempre
  contra un mismo train de referencia, que se registra.
- Los puzzles enlazan su partida de origen: se excluyen los que vengan de partidas de train.

## 6. Duplicados en train

- **Decisión**: se empieza sin tratarlos y se guarda el número de repeticiones. En este hito se compara
  con ponderar por la raíz de las repeticiones. Agregar por posición queda fuera del hito.

## 7. Posiciones por partida

Las posiciones de una partida comparten resultado: 8 M de posiciones aportan solo unos 100.000
resultados independientes, y el value puede memorizar partidas. Cuántas posiciones se toman de cada
partida será configurable.
