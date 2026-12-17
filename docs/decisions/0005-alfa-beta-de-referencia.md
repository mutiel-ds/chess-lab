# 0005 — Alfa-beta de referencia con evaluación por material

- Fecha: 2026-12-16
- Estado: aceptada (2026-12-17)
- Relacionada: 0001 §7 y §9; 0003; `SPEC.md` §6

## 1. Qué es

`AlphaBetaPlayer` (`players/alphabeta.py`) es el segundo peldaño de la escalera de rivales:
negamax con poda alfa-beta a profundidad fija (3 por defecto). **No es el motor**, y su evaluación
por material nunca se usa como señal de entrenamiento.

## 2. Evaluación y puntuaciones

- Material en **centipeones enteros** (P 100, N 300, B 300, R 500, Q 900), desde el bando que
  mueve. Enteros para que los empates sean exactos; centipeones para poder afinar sin cambiar la
  escala.
- Mate: `±(100000 − ply)`, así prefiere el mate más corto y retrasa el que recibe.
- Tablas (0): ahogado, material insuficiente, 75 jugadas y quíntuple repetición, las mismas que
  terminan una partida en `play_game`. (Ver la actualización del final: la triple repetición y las 50 jugadas también se puntúan.)

## 3. Quiescencia: activada por defecto

- **Decisión**: `quiescence=True`. En las hojas se siguen solo las capturas; el bando que mueve
  puede quedarse con el balance actual (*stand pat*).
- **Alternativa**: desactivada.
- **Por qué**: sin ella sufre el efecto horizonte (a profundidad 1 cambia dama por peón defendido),
  y sería un rival demasiado débil y errático para medir. Cuesta más nodos en posiciones tácticas
  (ver tabla).
- **Límites**: estando en jaque también puede hacer *stand pat*, y las respuestas al jaque que no
  son capturas no se exploran por debajo de la profundidad nominal. Un mate o ahogado en el propio
  nodo sí se detecta.

## 4. Determinismo

Sin aleatoriedad. Entre jugadas con la misma puntuación se elige **la primera en orden UCI**. En la
raíz la ventana llega hasta `mejor − 1`, de modo que los empates se puntúan de forma exacta.

Consecuencia: desde la posición inicial juega `a2a3`, y contra un rival determinista todas las
partidas desde la misma posición son iguales. La arena necesita aperturas variadas.

## 5. Ordenación de jugadas

Capturas primero por MVV-LVA (víctima más valiosa; a igual víctima, atacante menos valioso),
usando el tipo de pieza como rango (el rey es el último atacante). Después, el resto en el orden
de `python-chess`. No hay tabla de transposiciones, *killer moves* ni profundización iterativa: se
añadirán solo si hace falta un rival más fuerte y el profiling lo justifica.

## 6. Coste medido

Una jugada a profundidad 3 en Windows nativo (CPU, un hilo, Python 3.13):

| Posición | Quiescencia | Nodos | Tiempo |
|---|---|---|---|
| Inicial | sí | 1432 | 0,03 s |
| Inicial | no | 1299 | 0,03 s |
| Italiana (4.ª jugada) | sí | 3718 | 0,10 s |
| Italiana (4.ª jugada) | no | 1737 | 0,04 s |
| *Kiwipete* (muy táctica) | sí | 9664 | 0,30 s |
| *Kiwipete* (muy táctica) | no | 2304 | 0,07 s |

Son tiempos de una sola máquina, orientativos; no miden fuerza de juego.

## Actualización (2026-12-17): tablas reclamables

- **Cambio**: dentro de la búsqueda, una posición que aparece por **tercera vez** (contando el
  historial real de la partida, porque el jugador recibe la pila de jugadas) o con la **regla de 50
  jugadas** cumplida (`halfmove_clock >= 100`) vale 0. Un mate en esa misma jugada sigue ganando.
- **Por qué**: la arena reclama estas tablas en cuanto se producen (como `fastchess`, nota 0006). Con
  la versión anterior el alfa-beta no las veía: yendo ganando podía repetir y regalar medio punto, y
  yendo perdiendo no buscaba la repetición que lo salvaba.
- **Alternativa**: mantener la regla original (solo las tablas automáticas). Descartada porque
  falsea la medición: el rival jugaría peor de lo que su evaluación permite en el entorno donde se
  le mide.
- **Consecuencias**: la regla de 75 jugadas y la quíntuple repetición quedan subsumidas (ya se ha
  reclamado antes), aunque se conservan por si se juega sin reclamar. El valor de una posición ya no
  depende solo de ella sino del camino (sin tabla de transposiciones no hay problema, pero habrá
  que tenerlo en cuenta si se añade). El test de 75 jugadas con reloj 148 ya no es válido y se
  corrigió en un commit aparte.
