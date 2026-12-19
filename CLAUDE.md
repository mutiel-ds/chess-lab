# CLAUDE.md

Proyecto: motor de ajedrez con red neuronal + MCTS (ver `SPEC.md`, que manda en caso de duda). Idioma de trabajo: español; código y comentarios técnicos en inglés.

## Cómo colaborar

El objetivo del proyecto es que yo aprenda, no solo obtener código.

- **Núcleo** (encoder y máscara de jugadas, `TargetBuilder` y loss, PUCT/MCTS, bucle de self-play): no escribas la implementación salvo que te lo pida. Explica el concepto, propón la interfaz y los tests, y revisa lo que escriba yo.
- **Estructura** (backbone y cabezas, dataset, arena, alfa-beta de referencia, adaptador UCI): escribe tú; explícame las decisiones no triviales.
- **Andamiaje** (CI, configs, scripts, README): hazlo directamente.
- **TDD siempre**: primero los tests (los escribe Claude, también en Núcleo), en un commit propio y en rojo; después la implementación. Nunca se debilita un test para que pase.
- Si dudas del nivel de una tarea, pregunta.
- Si ves un error, un riesgo o una decisión de diseño discutible, dilo aunque no te lo pregunte.

## Reglas técnicas

- Python con `uv`; formato y lint con `ruff`; tipos con `mypy` en modo estricto (`src/` y `scripts/`); tests con `pytest`; mutation testing con `mutmut` (en local y en CI). CI en Linux, macOS y Windows.
- Cada PR que toca `src/` informa de los mutantes supervivientes del código cambiado: matarlos con un test o justificar que son equivalentes.
- PyTorch, código agnóstico al dispositivo (`cuda`, `mps`, `cpu`); nada de `.cuda()` directo.
- Todo (desarrollo, pruebas y entrenamiento) debe funcionar en Mac mini y en Windows nativo; WSL2 nunca puede ser requisito. Usa `pathlib`, scripts en Python o tareas de `uv` (no solo-bash) y rutas de binarios externos por configuración.
- Piezas intercambiables por contrato (`Encoder`, `Backbone`, `PolicyHead`, `ValueHead`, `TargetBuilder`, `Search`). Todo `Backbone` devuelve `[B, 64, d]`.
- Experimentos definidos por YAML en `configs/`; semillas fijas y registradas.
- Datos y pesos fuera de Git (Hugging Face Hub); métricas en W&B.
- Sin recompensas manuales por material.
- Optimizar solo tras hacer profiling. Rust/C++ únicamente si los números lo justifican.
- Licencia GPL-3.0.

## Evaluación

- Nunca afirmes que un cambio mejora el motor sin: número de partidas, rival, control (simulaciones o tiempo) e intervalo de confianza.
- Para sustituir una versión, usa SPRT con `fastchess`.
- Separar train/validación por meses; sin posiciones de train en validación.

## Documentación

- Cada decisión importante lleva una nota corta en `docs/decisions/` (qué se decidió, alternativas y por qué).
- El README mantiene la tabla de resultados con contra quién y en qué condiciones se midió.