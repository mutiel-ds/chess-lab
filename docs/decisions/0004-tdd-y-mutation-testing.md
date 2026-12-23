# 0004 — TDD y mutation testing con mutmut

- Fecha: 2026-12-16
- Estado: aceptada (decidida por el autor); umbral de puntuación pendiente de medir
- Relacionada: `SPEC.md` §3 y §8; `CLAUDE.md`

## 1. Tests antes que implementación

- **Decisión**: todo código nuevo sigue TDD. Claude escribe los tests primero, también en las piezas de Núcleo que implementa el autor, en un commit propio que falla; después llega la implementación. Un test no se debilita para que pase: si estaba mal, se corrige aparte y se explica.
- **Alternativas**: tests escritos junto a la implementación o después; tests escritos por quien implementa el Núcleo.
- **Por qué**: separar quién define el comportamiento de quién lo implementa evita tests que solo confirman el código escrito. El autor aprende implementando contra una especificación ejecutable.

## 2. Mutation testing con `mutmut`

- **Decisión**: `mutmut` (3.x) en local y en CI. Un mutante superviviente se mata con un test o se justifica como equivalente en el PR.
- **Alternativas**: solo cobertura de líneas; `cosmic-ray`.
- **Por qué**: la cobertura dice qué se ejecuta, no qué se comprueba; mutation testing detecta tests que no fallarían ante un bug. `mutmut` es el más sencillo de integrar con `pytest`.
- **Portabilidad**: `mutmut` 3 funciona en Linux, macOS y Windows. En Windows no hay `fork`, así que usa `spawn` (un proceso por mutante) y va más lento; cumple la regla de no depender de WSL2.
- **En CI**: un job aparte en Linux (el más rápido). Al principio solo informa; cuando haya línea base se fija un umbral mínimo de puntuación y pasa a ser bloqueante. Esto se decide en una nota posterior con los números.
- **Coste**: mutation testing es lento. Si el tiempo de CI se dispara, se limita a los módulos tocados por el PR. Aplicado el 2026-12-23, cuando la pasada completa superó la media hora:
  - En un PR, `scripts/mutation_run.py --base` prueba solo los módulos de `src/` que cambian. La batería de tests sigue siendo la completa.
  - En `main` se siguen probando todos: un test debilitado de un módulo que el PR no toca no se detecta en el PR, pero sí tras el merge.
