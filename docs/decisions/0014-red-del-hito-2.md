# 0014 — Red del hito 2: ResNet, cabezas, configuración y checkpoints

- Fecha: 2026-12-20
- Estado: aceptada (2026-12-22)
- Relacionada: 0001 §4 y §6; 0002 §2 y §4; 0010; `SPEC.md` §3 y §4

Código en `src/chess_engine/models/`; configuración por defecto en `configs/models/resnet6x64.yaml`.

## 1. Contratos

- **Decisión**: `Backbone`, `PolicyHead` y `ValueHead` son clases base abstractas de `nn.Module`
  (`models/base.py`). Cada una expone `d`. `Network` las recibe ya construidas y comprueba que `d`
  coincide; devuelve `NetworkOutput(policy, value)`, un `NamedTuple`.
- **Alternativa**: `typing.Protocol`. Más flexible, pero con la clase base el error de una pieza que no
  cumple sale al construirla, no en la primera pasada.
- **Orden de las casillas**: el token `i` es la casilla orientada `rank·8 + file`, como `python-chess`.
  `grid_to_tokens` hace `flatten(2).transpose(1, 2)`; con `transpose` antes de `flatten` la forma no
  cambia pero las casillas quedan numeradas por columna. Lo cubre un test que perturba una casilla y
  comprueba que cambia su token y no el de su transpuesta.

## 2. Backbone ResNet

- **Decisión**: capa inicial 3×3 + `blocks` bloques residuales (conv-BN-ReLU-conv-BN, suma, ReLU) de
  `filters` canales, sin bias en las convoluciones (las sigue una BN). Por defecto 6 y 64. `d = filters`.
- **BatchNorm**: en modo evaluación usa estadísticas guardadas, así que una posición no depende del resto
  del lote (test). En entrenamiento sí depende del lote, como es habitual.
- No hay cabeza convolucional propia (como la de AlphaZero): las cabezas trabajan sobre los 64 tokens, que
  es lo que permite sustituir la ResNet por un transformer sin tocarlas.

## 3. Cabeza de policy: producto escalar frente a capa lineal por token

Origen-destino, `logit[o, t]` con índice `o·64 + t`; subpromociones con `d → 9` sobre los tokens 48 a 55
(`4096 + columna·9 + dirección·3 + pieza`, ver 0002). **No enmascara** jugadas ilegales.

| | `from_to` (por defecto) | `linear_from_to` (comparación) |
|---|---|---|
| Fórmula | `<from(x_o), to(x_t)> / √dim` | `W[t] · x_o + b[t]` |
| Parámetros extra con d=64 | 8.320 + 585 (promociones) = 8.905 | 4.160 + 585 = 4.745 |
| El destino lee su propio token | sí | no, solo es una posición en el vector de salida |
| Aprende "casillas relacionadas" | por producto de embeddings: una casilla se describe una vez y se usa de origen y destino | cada origen debe codificar todo lo que necesita saber de todos los destinos |

- **Decisión**: `from_to` por defecto. La división por `√dim` mantiene la varianza de los logits
  independiente de `dim`, como en la atención. `linear_from_to` queda registrado para una ablación.
- **Por qué**: el destino ve la posición (qué hay en `t`, si está atacada…) y no tiene que
  adivinarla el token de origen; además escala a otros backbones sin reservar 64 salidas por token.
- **Coste**: unos 4.000 parámetros más; es despreciable frente a los ~455.000 del backbone.
  Si de verdad aporta algo es una pregunta para una ablación con datos, no para esta nota.
- **Alternativa no implementada**: 8×8×73 de AlphaZero (descartada en 0001).

## 4. Cabeza de value

- **Decisión**: `d → 8` por token, ReLU, aplanar los 64 tokens (512), `→ 128` con ReLU, `→ 3`.
- **Salida**: **logits**, no probabilidades, en el orden victoria, tablas, derrota de quien mueve.
  El `softmax` (o `log_softmax`) lo pone la loss. El orden lo fija la convención del `TargetBuilder`
  (0012); la red no lo distingue, solo lo aprende.
- **Por qué aplanar y no promediar**: promediar los tokens pierde dónde está cada rasgo.
- **Alternativa**: un solo escalar en [-1, 1]; descartada en 0001.

## 5. Construcción desde YAML

- **Decisión**: claves `encoder`, `backbone`, `policy_head`, `value_head` (las del ejemplo de `SPEC.md`
  §4). Cada entrada es un nombre o `{name: ..., opciones}`. `build_network(config, seed=None)` rellena
  los valores por defecto y los guarda en `network.config`; un nombre, opción o clave desconocidos dan un
  `ValueError` que enumera los válidos, como `players/registry.py`.
- **Por qué guardar la config resuelta**: si mañana cambia un valor por defecto, un checkpoint antiguo
  sigue reconstruyendo la red con la que se entrenó.
- Las claves `target` y `search` del ejemplo de `SPEC.md` son de otras piezas: `build_network` las
  rechaza. Quien lea el YAML de un experimento debe pasar solo la sección del modelo.
- **Semilla**: con `seed`, los pesos iniciales son reproducibles y el estado aleatorio global no se toca
  (`torch.random.fork_rng`).

## 6. Checkpoints

- **Decisión**: un fichero de `torch.save` con `format_version` (1), `model_config`, `state_dict` en CPU,
  `metadata` (con `torch_version` añadida) y `training_state` opcional (optimizador, paso, semillas: lo
  rellena el entrenamiento). Se carga con `weights_only=True` y `map_location="cpu"`; la red sale en
  modo evaluación y en CPU, y quien la use la mueve al dispositivo.
- **Escritura**: fichero temporal en la misma carpeta, `fsync` y `os.replace`; si algo falla, el
  checkpoint anterior queda intacto y no sobra ningún temporal.
- **Versión desconocida**: `ValueError` con la versión leída y las admitidas.
- **Alternativas**: `safetensors` (solo tensores: habría que guardar la config y el estado del
  optimizador aparte); guardar el módulo entero con pickle (ata el fichero al código y no se puede
  cargar con `weights_only`).
- **Límite**: `metadata` y `training_state` solo admiten diccionarios, listas, números, cadenas y
  tensores. Es la contrapartida de `weights_only`.

## 7. Qué no está comprobado

MPS real (no hay Mac en esta sesión); el test del acelerador usa CUDA aquí y se salta en el CI de CPU.
Nada de esto dice algo sobre la fuerza de la red: no se ha entrenado.
