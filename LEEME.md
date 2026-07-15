# FOLD-Q4 para DeepSeek-V4-Flash

FOLD-Q4 consigue que un modelo Mixture-of-Experts demasiado grande pueda caber en menor espacio conservando un conjunto menor de expertos reales y haciendo que los huecos restantes reutilicen al experto conservado más parecido, sin reentrenar el modelo.

Este repositorio convierte esa idea en una prueba reproducible para el GGUF de DeepSeek-V4-Flash sobre un fork de `llama.cpp`. Parte de la consolidación de expertos propuesta por [ConMoE](https://arxiv.org/html/2605.29350v1), pero añade la selección específica, la compactación física del GGUF y el runtime necesario para ejecutarlo con ROCm/HIP.

## Estado honesto

La configuración demostrada conserva 192 de los 256 expertos en cada una de las 43 capas MoE. El router no cambia y sigue eligiendo seis expertos lógicos por token. El resultado original ocupa cuatro shards y aproximadamente 110,17 GiB.

El caso probado es exactamente el siguiente:

- `llama.cpp` b9991, commit `e920c523e3b8a0163fe498af5bf90df35ff51d25`.
- Ryzen AI Max+ 395 / Radeon 8060S (`gfx1151`).
- Backend HIP/ROCm.
- Memoria unificada.
- Flash Attention.
- `GGML_CUDA_GRAPH_DISABLE_DSV4=1`.
- Contexto 32.000, batch 2.048 y micro-batch 512.
- Especulación local `ngram-mod` para la demostración interactiva.

El flag de graphs no desactiva todos los graphs. Rechaza solamente los candidatos que contienen nodos reconocibles de DeepSeek V4. En la plataforma probada, el IQ3 original también producía texto corrupto con replay de HIP graphs; por tanto, ese problema no lo creó FOLD.

No afirmamos todavía que FOLD-Q4 iguale al Q4 completo en benchmarks estándar, tampoco que reduzca el cómputo por token, ni tan siquiera que arregle de forma general ROCm. Mucho menos que sea estado del arte. `PAPER.md` separa con claridad lo demostrado de lo pendiente.

## Qué hace el script

El script implementa una sola orden reanudable que realiza el proceso completo:

1. Usa el fork indicado o clona el commit exacto probado.
2. Comprueba y aplica tres parches ordenados.
3. Compila las herramientas HIP de `llama.cpp`.
4. Mide el IQ3 sin plegar.
5. Recoge matrices de importancia con corpus de calibración separados.
6. Selecciona conjuntamente los expertos representativos.
7. Construye mapas de identidad, sustitución semántica y ejecución compacta.
8. Verifica que el mapa identidad sea neutro.
9. Mide la degradación de sustituir expertos sobre el IQ3 completo.
10. Si la puerta semántica pasa, copia físicamente solo los expertos Q4 conservados.
11. Mide velocidad, perplexity final y una generación determinista.
12. Produce informe, manifiesto con hashes, logs y una demostración lista para ejecutar.

El estado queda ligado a los hashes del script y de los parches, al commit y diff del runtime, a los modelos, a los corpus y a los parámetros materiales. Así no se mezclan resultados antiguos con un runtime nuevo, que fue uno de los grandes escollos del trabajo inicial.

## Qué parches se incluyen

- `0001-dsv4-fold-runtime.patch`: permite que el router mantenga 256 IDs lógicos mientras los tensores contienen menos expertos físicos.
- `0002-duplicate-physical-expert-ids.patch`: enumera correctamente todas las rutas cuando varios IDs lógicos top-k acaban en el mismo experto físico.
- `0003-dsv4-selective-graph-workaround.patch`: rechazo selectivo y diagnóstico de HIP graphs.

No se incluye el experimento que forzaba MMQ durante decode ni los probes de fusión. Fueron instrumentos de diagnóstico y no son necesarios para el resultado funcional.

## Requisitos

Necesitas Linux, Python 3.10 o posterior, Git, CMake, compilador C/C++, ROCm/HIP, `rocminfo` y NumPy. También hacen falta:

- El primer shard de un IQ3 de DeepSeek-V4-Flash; `llama.cpp` encuentra los demás.
- Todos los shards del Q4 original sin modificar.
- Corpus de calibración y evaluación independientes.
- Espacio suficiente para IQ3, Q4 original, salida compacta y directorio de trabajo. Más de 400 GiB es una previsión práctica razonable para los ficheros demostrados.
- Memoria suficiente para el contexto elegido. En la APU de 128 GB se necesita memoria unificada y margen para KV y buffers temporales.

El programa no descarga ni redistribuye pesos.

## Inicio rápido

```bash
git clone https://github.com/TU_CUENTA/llama.cpp.git /models/llama.cpp-fold
git -C /models/llama.cpp-fold checkout e920c523e3b8a0163fe498af5bf90df35ff51d25

python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements.txt
```

Comprueba los parches sin modificar el fork:

```bash
python3 fold_q4.py patch-check --llama-dir /models/llama.cpp-fold
```

Para una demostración de infraestructura puedes generar corpus sintéticos y deterministas:

```bash
python3 fold_q4.py prepare-corpora --output-dir "$PWD/corpora"
```

Estos textos sirven para probar el mecanismo, pero **no** son un benchmark científico. Para publicar resultados hay que usar corpus representativos e independientes y conservar sus hashes.

Ejecuta o reanuda todo el experimento:

```bash
python3 fold_q4.py run \
  --work-dir /models/fold-q4-work/reproduction \
  --llama-dir /models/llama.cpp-fold \
  --iq3 /models/DeepSeek-V4-Flash-IQ3/DeepSeek-V4-Flash-IQ3-00001-of-00004.gguf \
  --q4-glob '/models/DeepSeek-V4-Flash-Q4/*.gguf' \
  --cal-dir "$PWD/corpora/calibration" \
  --eval-dir "$PWD/corpora/evaluation" \
  --output /models/fold-q4-work/output/DeepSeek-V4-Flash-FOLD-Q4.gguf \
  --backend hip \
  --gfx gfx1151 \
  --keep 192 \
  --no-adaptive \
  --demo-ctx 32000 \
  --demo-batch 2048 \
  --demo-ubatch 512 \
  --target-tps 8
```

El glob del Q4 debe ir entre comillas y debe coincidir con todos y solo los shards de entrada. El preflight comprueba la arquitectura, el número de shards, las dimensiones MoE, el espacio libre y que calibración y evaluación sean ficheros distintos.

Si este repositorio se coloca dentro del fork de `llama.cpp`, puedes omitir `--llama-dir`. Los parches que ya estén aplicados se detectan y no se duplican.

## Ejecutar la demostración

Cuando todos los checks hayan pasado:

```bash
python3 fold_q4.py demo --work-dir /models/fold-q4-work/reproduction
```

También queda generado:

```bash
/models/fold-q4-work/reproduction/DEMO.sh
```

Para servir una API local:

```bash
python3 fold_q4.py serve \
  --work-dir /models/fold-q4-work/reproduction \
  --host 127.0.0.1 \
  --port 8080 \
  --ctx-size 32000
```

## Los tres checks implementados

| Mapa | Modelo empleado | Qué demuestra |
|---|---|---|
| `fold-identity.map` | IQ3 completo, 256 expertos | El camino nuevo del mapa debe ser numéricamente neutro. |
| `fold-semantic.map` | IQ3 completo, 256 expertos | Aísla el efecto de sustituir 256 expertos lógicos por 192 representantes. |
| `fold-compact.map` | Q4 físico, 192 expertos | Traduce los IDs lógicos a los slots que realmente existen en el GGUF reducido. |

Por defecto, la degradación media ponderada de PPL no puede superar el 1,5% y el peor dominio no puede superar el 3%. Si falla, el script no escribe más de 100 GiB de salida. `--force-semantic` permite investigar, pero marca el resultado como experimental.

La validación final repite PPL sobre el GGUF compacto y la compara con el IQ3 semántico ya validado. El peor dominio no puede empeorar más de un 10% por defecto. Es un límite holgado entre cuantizaciones para detectar una copia o un runtime rotos, no una afirmación de paridad. Si falla, no se ofrece la demostración interactiva. Después se hace una generación determinista cuyo log requiere revisión humana: completar sin errores demuestra que el artefacto se ejecuta, pero no demuestra por sí solo que la respuesta tenga calidad.

`llama-bench` solo mide velocidad. Nunca se usa como prueba de corrección.

## Comandos útiles

```bash
# Estado
python3 fold_q4.py status --work-dir /models/fold-q4-work/reproduction

# Reanudar tras una interrupción: repetir exactamente la orden run
python3 fold_q4.py run [los mismos argumentos]

# Invalidar conscientemente una etapa y todas las posteriores
python3 fold_q4.py run [los mismos argumentos] --restart-from semantic_gate

# Añadir hashes de los enormes modelos fuente al manifiesto final
python3 fold_q4.py run [los mismos argumentos] --hash-inputs

# Probar selector, mapas y compactador con un GGUF diminuto generado al vuelo
python3 fold_q4.py self-test --llama-dir /models/llama.cpp-fold
```

Usa un directorio de trabajo nuevo cuando cambies modelo, corpus, presupuesto de expertos, commit o parches.

## Errores habituales

- **Conflicto de patch:** ejecuta `patch-check`. Un fork muy posterior a b9991 necesita portar y revisar los cambios.
- **Fallo de asignación de memoria:** reduce contexto/batches, libera otros procesos y comprueba la memoria unificada.
- **Texto repetitivo o ajeno al prompt:** restaura el rechazo selectivo DSV4. Una velocidad enorme con texto corrupto no es una mejora.
- **Fallo de identidad:** detente; no se puede confiar en ninguna medición posterior.
- **Fallo semántico:** mejora la calibración o conserva más expertos.
- **Muchos `graph rejected`:** es normal con `--graph-debug`; sin ese flag el log no debería inundarse.
- **Vulkan:** sigue siendo experimental y no fue la vía funcional en la APU probada.

## Artefactos finales

El directorio de trabajo contiene `REPORT.md`, `report.json`, `MANIFEST.json`, `state.json`, el plan JSON, los tres mapas, todos los logs y `DEMO.sh`. El manifiesto registra hashes de corpus, mapas, parches, script y GGUF resultante. Con `--hash-inputs` también calcula los hashes de los modelos fuente, aunque recorrer cientos de gigabytes tarda.

Para una publicación honesta, conserva además las versiones de ROCm y hardware, ejecuta benchmarks estándar y compara en condiciones idénticas contra el Q4 completo siempre que exista una plataforma capaz de cargarlo.

## Origen y aportación

ConMoE aporta la idea central de reutilizar expertos preentrenados como prototipos y redirigir hacia ellos los slots originales sin fusionar pesos ni reentrenar. FOLD-Q4 la adapta a DeepSeek-V4-Flash, cambia el criterio de selección y materializa de verdad el ahorro en GGUF y `llama.cpp`/ROCm.

La diferencia exacta, la formulación matemática, los resultados históricos y los límites están en `PAPER.md`. Las dimensiones oficiales del modelo están en su [configuración de DeepSeek](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/main/config.json), y la investigación de ROCm está relacionada con el [issue #25436 de `llama.cpp`](https://github.com/ggml-org/llama.cpp/issues/25436).

## Licencia

Los scripts y parches de este repositorio se publican con licencia MIT. Los modelos, corpus, `llama.cpp` y trabajos citados conservan sus licencias y condiciones propias.
