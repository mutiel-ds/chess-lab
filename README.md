# chess-lab

Motor de ajedrez con red neuronal (policy + value) y MCTS, escrito para aprender cada pieza.
Los objetivos, la arquitectura y los hitos están en [`SPEC.md`](SPEC.md); las decisiones, en
[`docs/decisions/`](docs/decisions/).

Estado: hito 1 (base) en construcción. Por ahora solo hay un jugador aleatorio y la función que
juega una partida.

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

## Resultados

Todavía no hay mediciones.

| Versión | Rival | Partidas | Control | Resultado | IC 95 % |
|---|---|---|---|---|---|

## Licencia

[GPL-3.0](LICENSE).
