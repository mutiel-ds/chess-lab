# 0002 — Codificación de jugadas, orientación y salida del encoder

- Fecha: 2026-12-16
- Estado: **propuesta** (pendiente de aprobación del autor)
- Relacionada: 0001 §5 y §6; `SPEC.md` §4 y §10

## 1. Orientación: espejo vertical

- **Propuesta**: cuando mueven las negras, tablero y jugadas se transforman con `chess.square_mirror` (espejo de filas: a1↔a8). Los colores también se intercambian: los planos "propios" son siempre los del bando que mueve.
- **Alternativa**: rotación de 180°.
- **Por qué**: con el espejo, el rey sigue en la columna e y los enroques son siempre e1→g1 o e1→c1, así que la red ve el mismo patrón con los dos colores. La rotación cambia el flanco de rey por el de dama.
- **Consecuencia**: la ida y vuelta (jugada → índice → jugada) se testea también con las negras.

## 2. Espacio de jugadas: 4096 + 72 = 4168 índices

- **Propuesta**:
  - Índices `0..4095`: `from * 64 + to` en coordenadas orientadas. Incluye la promoción a dama.
  - Índices `4096..4167`: subpromociones. En coordenadas orientadas una promoción siempre va de la fila 7 a la 8, así que basta con columna de origen (8) × dirección (izquierda, recta, derecha: 3) × pieza (caballo, alfil, torre: 3) = 72.
- **Alternativas**: 66 índices exactos (Leela), quitando las 6 capturas imposibles desde las columnas a/h; cabeza de subpromoción aparte; codificación 8×8×73 de AlphaZero.
- **Por qué 72 y no 66**: la fórmula es directa y las 6 combinaciones imposibles nunca son legales, así que la máscara las anula sin coste.
- **Encaje con `[B, 64, d]`**: los 72 logits salen de una capa lineal `d → 9` aplicada a los 8 tokens de la fila 7 (orientada).
- **Índice → jugada necesita el tablero**: `from*64+to` de un peón que llega a la última fila es promoción a dama, y `python-chess` exige indicar la pieza. La decodificación recibe el tablero; esto lleva un test propio.

## 3. Salida del encoder en numpy

- **Propuesta**: el encoder devuelve `numpy.float32` `[20, 8, 8]` por posición; el apilado en `[B, 20, 8, 8]` y la conversión a tensor los hace el dataloader. Torch entra como dependencia en el hito 2.
- **Alternativa**: devolver directamente `torch.Tensor`.
- **Por qué**: el hito 1 no necesita torch y el CI de tres sistemas va mucho más ligero; además, los workers de datos y de self-play pueden codificar sin tocar el dispositivo.
