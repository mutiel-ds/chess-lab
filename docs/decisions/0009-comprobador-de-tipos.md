# 0009 — Comprobador de tipos: mypy en modo estricto

- Fecha: 2026-12-19
- Estado: aceptada (2026-12-19)
- Relacionada: `SPEC.md` §3; 0004 (TDD y mutation testing)

## Contexto

El código usa anotaciones de tipos (python-chess 2.x, numpy) y nada las valida. Se ha
probado el mismo código (`src/` y `scripts/`) con los tres candidatos en Windows, con
Python 3.13.

| | mypy (estricto) | pyright (básico/estricto) | ty 1.5 |
|---|---|---|---|
| Madurez | La más larga; referencia del ecosistema | Madura, muy usada (Pylance) | Joven (Astral), 1.x desde hace poco |
| Diagnósticos en `src/`+`scripts/` | 13 (3 por falta de stubs de `yaml`) | 7 | 4 |
| Errores en `encoding/` | 0 | 0 (también en estricto) | 0 |
| python-chess 2.x y numpy | Bien (ambos llevan tipos; numpy sin plugin) | Bien | Bien |
| Instalación | Solo Python | Descarga Node.js la primera vez | Binario único |
| Windows/macOS/Linux | Sí | Sí, con Node | Sí |

Los cinco problemas reales (`arena.py:67`, `mutation_report.py:31`, `game.py:87`,
`report.py:9`, `alphabeta.py:58`) los ven mypy y pyright; ty no ve el de `arena.py:67`
(desempaquetado con `*`). ty detecta menos que los otros dos en esta base de código.

## Decisión

**mypy con `strict = true`** y `warn_unreachable`, sobre `src/` y `scripts/` (tests fuera
por ahora), más `types-PyYAML` como dependencia de desarrollo.

- Es el más maduro y no añade dependencias de runtime (pyright requiere Node).
- El modo estricto exige anotar todo, que es lo que el proyecto ya hace; el código de
  `encoding/` pasa limpio, así que no hay coste de adopción ahí.
- Más rápido de añadir a CI que pyright y con comportamiento estable entre sistemas.

## Alternativas

- **pyright**: igual de capaz y algo más preciso con el estrechamiento de tipos, pero
  necesita Node. Opción razonable si en el futuro se usa Pylance en el editor.
- **ty**: muy rápido, pero encuentra menos errores y sigue siendo joven. Revisable más
  adelante; migrar sería cambiar un comando y la configuración.

## Consecuencias

- Los `assert`/`cast` añadidos para satisfacer al comprobador llevan un comentario que
  explica la invariante en la que se apoyan. No se usa `type: ignore`.
- Los tests no se comprueban todavía; ampliarlo es añadir `tests` a `files`.
