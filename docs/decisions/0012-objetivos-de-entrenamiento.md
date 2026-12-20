# 0012 — Objetivos de entrenamiento: evaluación a WDL y mezcla

- Fecha: 2026-12-20
- Estado: aceptada (2026-12-20); faltan los parámetros ajustados
- Relacionada: 0001 §6 y §7; 0011; `SPEC.md` §4 y §5

## 1. De centipeones a WDL

- **Decisión**: curva logística de dos parámetros, con `c` = evaluación desde quien mueve y `σ` la
  función logística:

  ```
  P(victoria) = σ((c − a) / b)
  P(derrota)  = σ((−c − a) / b)
  P(tablas)   = 1 − P(victoria) − P(derrota)
  ```

  Con `a ≥ 0` y `b > 0` las tres son válidas. `a` controla las tablas y `b` la pendiente. Se ajustan con
  los resultados de train; el piloto usa valores provisionales.
- **Alternativas**:
  - Modelo de Stockfish de `python-chess`: describe partidas entre motores. Con 0 centipeones y ply 40
    da un 98,6 % de tablas.
  - Fórmula de Lichess: ajustada a humanos, pero no contempla tablas.
- **Por qué**: deja la evaluación en la misma escala que el resultado con el que se mezcla.
- **Mates**: victoria o derrota segura.

## 2. A qué posición corresponde cada evaluación

`[%eval]` va detrás de una jugada, describe la posición **después** de ella y se expresa desde las
blancas. La evaluación de la posición en la que se elige la jugada `n` está en el comentario de la
jugada `n − 1`, y con negras se cambia el signo.

## 3. Mezcla

- **Decisión**: `λ·eval + (1 − λ)·resultado`, λ = 0,5, con los dos términos como WDL de quien mueve.
- **Sin evaluación** (por ejemplo, la posición inicial): se usa solo el resultado.
- **Alternativa**: descartar esas posiciones. Perdería ejemplos válidos para la policy.

## 4. Qué log-loss se informa

Con objetivos mezclados, el mínimo del log-loss es la entropía del objetivo, no cero. Se informan dos:
contra la mezcla (lo que se optimiza) y contra el resultado real (comparable entre valores de λ).

## 5. Elección de jugada sin búsqueda

La jugada legal más probable por defecto; temperatura y semilla son opcionales.
