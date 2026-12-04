# SERAPH en el portátil · contexto para Codex y Antigravity

**Traspaso del 3 de diciembre de 2026.** SERAPH es un asistente científico en español con personalidad paisa. La prioridad inmediata es la clase de cálculo diferencial del **sábado 5 de diciembre de 2026**. Abran este repositorio y desarrollen sobre la rama `main`. La base de la aplicación es el commit `22551d3` de `seraph-v4-education-preview`. La rama histórica `master` del escritorio es anterior. El motor de cálculo y la pizarra de límites y transformaciones ya están implementados.

## Primer inicio en Windows x64

1. Instalar Git (o GitHub Desktop), Python **3.12 de 64 bits** y Node.js **22.12 o posterior** con npm, si faltan. Usar la cuenta de GitHub con acceso al repositorio privado. Clonarlo desde GitHub Desktop o ejecutar `git clone https://github.com/juangltesla-lab/SERAPH.git`.
2. Desde la carpeta clonada, copiar `.env.example` a `.env` una única vez y abrirlo en un editor local. Introducir `GEMINI_API_KEY` para razonamiento y `FISH_API_KEY` para voz. Las claves se leen en el servidor en el arranque. Conservar `.env` fuera de Git y reiniciar SERAPH después de editarlo.
3. Ejecutar `iniciar.cmd`. También se puede ejecutar `powershell -NoProfile -ExecutionPolicy Bypass -File .\iniciar.ps1`. El primer arranque requiere Internet, espacio para unos 2,8 GB de modelos de visión/razonamiento, más las librerías y el entorno. El lanzador prepara Python y npm; el arranque descarga Vosk y el motor/modelos locales con comprobación de integridad cuando faltan. La voz Piper se descarga por separado como respaldo offline.
4. Abrir [SERAPH en este equipo](http://127.0.0.1:8765/). Permitir micrófono y cámara en el navegador cuando Windows lo solicite. En el primer turno, habilitar reproducción de audio mediante una interacción si el navegador la bloquea. Entrar en Lab → Cálculo e introducir `x^3-3*x`. En `x=1` la tangente debe ser horizontal; en `x=0` la pendiente vale −3. Cambiar `h`, pausar y retomar. Repetir por texto y con el micrófono del portátil.

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
notepad .env
.\iniciar.cmd
```

Los modelos y la base de datos se guardan por usuario en `%LOCALAPPDATA%\Seraph-PC`. El clon crea un perfil nuevo. Los archivos de conversación, cámara y micrófono personales no forman parte del proyecto publicado. En este traspaso se conservan el código, el historial de la línea activa, ejemplos, licencias, pruebas, archivos FITS del banco y los modelos científicos de Kronox. El catálogo remoto, la calidad de la red, los controladores y los permisos físicos dependen del equipo.

## Dónde continuar

| Área | Entradas que conviene leer primero |
|---|---|
| Inicio, sesión y configuración | `iniciar.ps1`, `app/launch.py`, `app/assets.py`, `app/config.py`, `app/main.py`, `app/session.py`. Proveedores intercambiables y herramientas en `app/cognitive/llm_adapter.py` y `app/tools.py`. La configuración prevista es Gemini + Fish; el proyecto también tiene adaptadores opcionales. El arranque Windows gestiona llama.cpp para el modelo local. |
| Lenguaje, audio y pizarra | `app/cognitive/communication.py` clasifica bloques y genera el contrato dual; `usse.py`, `verbal.py`, `scientific_normalizer.py`, `phonetic_dict.py` y `math_repr.py` procesan voz y notación. `app/math.cjs` integra KaTeX/SRE. `app/cognitive/speech.py`, `app/tts_manager.py`, `app/fish.py` y `app/static/player.js` se encargan de síntesis/colas. `app/static/notebook.js` y `markdown_math.js` presentan las tarjetas. |
| Cálculo diferencial | `app/cognitive/calculus_engine.py` realiza los cálculos; `app/cognitive/calculus_tools.py::register_calculus_tools` conecta herramientas, estado de sesión y acciones visuales. `app/static/calculus_ui.js` y `app/static/lab.js` gestionan la gráfica y el laboratorio. En `app/main.py` están las rutas `/api/calculus/*`. Mantener las alternativas manuales al control por voz y el estado por sesión. |
| Pedagogía y memoria | `app/cognitive/adaptive_pedagogy.py`, `pedagogy.py`, `reasoning.py`, `app/storage.py`. Explicar qué cambia en la gráfica y por qué, respetar el nivel declarado y conservar preguntas intermedias. Confirmar comprensión mediante una predicción o un ejercicio. |
| Observatorio, física y HIL | `app/cognitive/astronomy.py` y `kronox_science.py`, Aladin Lite, `app/static/lab.js`; `app/cognitive/viz_engine.py` y `fluids_1d.py`/`fluids_2d.py`; `app/hil` y `SERAPH-HIL.md`. Mantener la integración física en seco y a petición del usuario. `THIRD_PARTY.md` registra las referencias. |

## Qué verificar el día de la clase

En el escritorio, el 2 de diciembre sobre `7c4770e` pasaron 9 pruebas USSE y 9 de V4. La prueba independiente encontró que una ecuación inline larga podía desaparecer de la narración y que una respuesta breve como «Detente» podía convertirse en una frase genérica sobre la pizarra. Se generaron dos WAV reales con el mismo texto sobre una pendiente negativa. Vosk reconoció «menos cuatro» para Fish y Piper y fusionó «pendiente es» en ambos. Fish entregó el primer paquete a los 2,21 s en esa muestra. Esa cifra no mide la latencia de una conversación completa.

Los commits `13e897c` y `22551d3` incorporan desambiguación de signos y exponentes, cálculo general y controles de visualización. **Sobre esta base**, las dos suites de cálculo y comunicación sumaron **23 pruebas aprobadas en el PC** antes de la publicación. La afirmación «60 fps» en el título de un commit no es una medición en el portátil. Siguen pendientes el micrófono real, la inteligibilidad en el aula, sincronía audio/subtítulos, interrupción durante habla y rendimiento de la animación en ese equipo.

Para repetir las pruebas después del primer arranque, desde la raíz, en una ventana nueva de PowerShell:

En la copia portátil preparada para publicar pasaron las mismas 23 pruebas y las 9 de USSE. Kronox abrió desde el clon los dos directorios e inventarió 96 FITS bajo su límite de 48 por directorio. La descarga de los dos archivos Piper se comprobó con un perfil vacío.

```powershell
$runtime = Join-Path $env:LOCALAPPDATA 'Seraph-PC\runtime-v1'
$py = Join-Path $runtime 'python\Scripts\python.exe'
$env:NODE_PATH = Join-Path $runtime 'js\node_modules'
$env:SERAPH_HOME = Join-Path $env:TEMP ('seraph-pruebas-' + [guid]::NewGuid())
& $py -B -m unittest -v tests.test_calculus_engine_and_speech_refinement tests.test_v4_education_and_communication
& $py -B -m tests.test_usse_universal_speech
```

**Guion de aceptación.** Introducir una función nueva; dibujar secante y tangente; aproximar `h` a cero desde ambos lados. Con `|x|` en cero observar pendientes laterales distintas. Con `(x²−1)/(x−1)` distinguir el hueco en `x=1` del límite 2. Verificar que `x⁴` no tiene inflexión en cero. Cambiar amplitud y vista desde teclado y voz, hacer una pregunta intermedia y restaurar el estado. Pedir una explicación de química o física con un rango, un signo negativo y una ecuación dentro de una frase. Escuchar la frase entera y comprobar que conserva la condición, el signo, la unidad y la magnitud.

## Encargo para el siguiente agente

«Lee este documento, `git status`, el último commit y las pruebas del motor antes de editar. Reproduce el problema en la versión del portátil. Prioriza que la clase pueda impartirse por texto incluso si falla un proveedor. Reutiliza los cálculos y controles existentes. Extiende el flujo contenido tipado → significado → texto oral → validación → síntesis → reproducción ordenada. Mantén LaTeX visible y reserva su lectura exacta para cuando se solicite. No añadas otra cadena de filtros si puedes corregir el punto donde se pierde el significado. Evita enviar resultados de herramientas en crudo a voz. Mide desde el fin del turno hasta el primer sonido y verifica con micrófono la interrupción y el descarte del audio anterior. Prueba una función que no aparezca en los ejemplos. Conserva el vínculo entre la ecuación, el punto o intervalo resaltado, el resultado calculado y la explicación. Registra commit, caso mínimo, resultado esperado, resultado observado y qué requiere hardware real. No publiques credenciales ni perfiles de estudiantes».

## Recursos que acompañan al portátil

`recursos/kronox/SphereX-Visualizations-main` contiene los dos bundles JSON E1/E2, el checkpoint temporal de referencia, el visor histórico, su README y las exposiciones FITS del banco local. `recursos/kronox/kronox-juan/public/demo` conserva los FITS de demostración con su identidad original. El motor usa estas rutas dentro del clon. `SERAPH_KRONOX_DATA_DIR` permite elegir otra carpeta que contenga los dos subdirectorios. El campo de un bundle precalculado y su número de bandas delimitan lo que puede afirmarse científicamente. Los productos remotos se consultan por su procedencia y cobertura.

La voz Piper de respaldo usa la revisión fijada en `scripts/preparar_voz_portatil.ps1` y verifica el SHA-256 antes de activar los dos archivos. El primer inicio puede continuar con Fish si la descarga de Piper está pendiente. Los archivos privados del usuario y las claves se gestionan localmente.
