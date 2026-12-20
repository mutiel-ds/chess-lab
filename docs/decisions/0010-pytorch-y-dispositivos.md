# 0010 — PyTorch: instalación por extras y selección de dispositivo

- Fecha: 2026-12-20
- Estado: aceptada (2026-12-20)
- Relacionada: 0001 §2; 0002 §3; `SPEC.md` §3

## 1. Extras `cpu` y `cuda`

- **Decisión**: PyTorch se instala con un extra, y los dos son incompatibles entre sí:

  | Equipo | Comando | Origen |
  |---|---|---|
  | Windows o Linux con GPU NVIDIA | `uv sync --extra cuda` | índice `cu132` de PyTorch |
  | Windows o Linux sin GPU, y CI | `uv sync --extra cpu` | índice `cpu` de PyTorch |
  | macOS | `uv sync --extra cpu` | PyPI (incluye MPS) |

- **Alternativa**: elegir por sistema operativo, sin extras. Más cómodo, pero el CI de Windows bajaría
  la versión con CUDA (unos 2 GB por trabajo, frente a unos 132 MB de la versión CPU).
- **Misma versión en los dos extras** (2.16): un resultado no cambia de versión de PyTorch al cambiar
  de equipo. Por eso se usa CUDA 13.2 y no 13.0, cuyo índice se queda en la 2.14.
- **Coste**: `uv sync` sin extra desinstala PyTorch. Hay que repetir el extra en cada `sync`.
- El nombre `cpu` confunde un poco en macOS: ahí también trae MPS.

## 2. Selección de dispositivo

- **Decisión**: `resolve_device(name)` en `src/chess_engine/device.py`. Con `"auto"` elige CUDA, luego
  MPS y por último CPU. Si se pide un dispositivo concreto que no está, **lanza un error**.
- **Alternativa**: caer a CPU en silencio. Descartada: un entrenamiento lanzado por error en CPU
  parecería funcionar y tardaría muchísimo más.
- `scripts/check_device.py` comprueba el dispositivo real: hace un paso de entrenamiento en CPU y en
  el dispositivo y compara los números. No va en el CI, que no tiene GPU utilizable.

## 3. Resto de dependencias del hito

`zstandard` (los volcados de Lichess van en `.zst` y el módulo estándar solo existe desde Python 3.14),
`wandb` y `huggingface-hub`. Entran juntas para que las PR en paralelo no choquen en `uv.lock`.
