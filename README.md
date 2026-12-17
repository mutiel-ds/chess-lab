# chess-lab

Motor de ajedrez con red neuronal (policy + value) y MCTS, escrito para aprender cada pieza.
Los objetivos, la arquitectura y los hitos están en [`SPEC.md`](SPEC.md); las decisiones, en
[`docs/decisions/`](docs/decisions/).

Estado: hito 1 (base) en construcción. Por ahora hay un jugador aleatorio y una arena mínima.

## Instalación

Requiere [uv](https://docs.astral.sh/uv/) y Python 3.13 o superior. Funciona en Windows, macOS y
Linux.

```
uv sync
```

## Lint y tests

```
uv run ruff check
uv run ruff format --check
uv run pytest
```

Mutation testing (lento; ver `docs/decisions/0004`):

```
uv run mutmut run
uv run python scripts/mutation_report.py
```

En Windows, usa `uv run mutmut run --max-children 2`: con el paralelismo por defecto
aparecen timeouts falsos.

## Arena

```
uv run python scripts/arena.py configs/arena/random_vs_random.yaml
```

Juega cada apertura con los colores cambiados y deja el PGN y el resumen (pentanomial, Elo e IC 95 %)
en `results/`. Ver [`docs/decisions/0006`](docs/decisions/0006-arena-y-estadistica.md).

## Resultados

Todavía no hay mediciones de fuerza; la única fila es un control de cordura de la arena.

| Versión | Rival | Partidas | Control | Resultado | IC 95 % |
|---|---|---|---|---|---|
| aleatorio | aleatorio | 400 | sin búsqueda | 48,50 % (W20 D348 L32) | 46,71 % a 50,29 % |

## Licencia

[GPL-3.0](LICENSE).
