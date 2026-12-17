# chess-lab

Motor de ajedrez con red neuronal (policy + value) y MCTS, escrito para aprender cada pieza.
Los objetivos, la arquitectura y los hitos están en [`SPEC.md`](SPEC.md); las decisiones, en
[`docs/decisions/`](docs/decisions/).

Estado: hito 1 (base) en construcción. Por ahora hay un jugador aleatorio, un alfa-beta de referencia,
una arena y un adaptador UCI.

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

Todavía no hay mediciones del motor; las filas son el control de cordura de la arena y la primera
medición de la escalera de rivales (alfa-beta de referencia contra aleatorio).

| Versión | Rival | Partidas | Control | Resultado | Puntuación e IC 95 % |
|---|---|---|---|---|---|
| aleatorio | aleatorio | 400 | sin búsqueda | W20 D348 L32 | 48,50 % (46,71 % a 50,29 %) |
| alfa-beta `21e89e1` | aleatorio | 240 (120 pares, 240 distintas) | alfa-beta d=3 + quiescencia; aleatorio sin búsqueda; sin límite de tiempo | W240 D0 L0 | 100,00 % (96,90 % a 100,00 %, Wilson); Elo no definido, cota inferior +597,9 |

Reproducir la segunda fila (unos 9,5 minutos en Windows, semilla 20261217):

```
uv run python scripts/arena.py configs/arena/random_vs_alphabeta.yaml
```

## Licencia

[GPL-3.0](LICENSE).
