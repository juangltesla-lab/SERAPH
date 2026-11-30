# Arquitectura actual de SERAPH

**Inspección del 25 de noviembre de 2026 en el PC de desarrollo.** SERAPH es una aplicación de escritorio servida al navegador. Un servidor Python administra las conversaciones, coordina modelos locales o remotos, ejecuta herramientas científicas y conserva el trabajo del usuario en SQLite. El navegador controla los dispositivos, dibuja el ojo 3D y reproduce la voz.

## Qué estaba funcionando

| Componente | Estado observado entre las 07:37 y las 07:41, hora de Colombia |
| --- | --- |
| Aplicación | FastAPI respondió en `127.0.0.1:8765`. El HTML y los archivos servidos de aplicación, ojo y laboratorio coincidieron byte por byte con los del proyecto. |
| Razonamiento | El enrutador informó modo `auto`, proveedor activo Gemini y modelo `gemini-2.5-flash`. Los perfiles rápido y avanzado apuntaban al mismo modelo. |
| Respaldo local | El proceso `llama-server.exe` respondió correctamente en `127.0.0.1:8091/health` y publicó el modelo con el alias `seraph-local`. |
| Entrada de voz | Vosk figuraba como transcriptor. La habilitación de entrada de voz en el servidor y el permiso del micrófono en cada navegador son estados independientes. |
| Salida de voz | Fish Audio figuraba como primera opción. La primera consulta indicó Piper como proveedor activo y una consulta posterior indicó Fish. El orden efectivo informado fue Fish → Piper → sintetizador del sistema. El campo activo es un estado compartido del servidor y puede cambiar entre segmentos. |
| Herramientas, laboratorio y escena | La API publicó 47 herramientas y seis simuladores de catálogo. La configuración visual indicó nueve anillos y calidad automática. |

## Procesos y comunicaciones

```mermaid
flowchart TD
    UI["Navegador · interfaz única, WebGL, cámara y Web Audio"]
    UI <-->|"WebSocket /ws · texto, PCM, controles y eventos"| S["FastAPI · Session por conexión"]
    UI <-->|"HTTP · captura, memoria, laboratorio y ajustes"| API["Rutas FastAPI"]
    S --> O["Clasificación, memoria, pedagogía y razonamiento"]
    S --> VAD["Silero en Pipecat → Vosk o STT compatible"]
    VAD --> O
    O --> R["Enrutador cognitivo"]
    API --> R
    R --> G["Gemini · red"]
    R --> L["llama.cpp + Qwen multimodal · PC"]
    O --> CAS["Validación científica · SymPy y Pint"]
    O --> TOOLS["Registro de herramientas"]
    API --> LAB["Laboratorio · motores numéricos y visualizaciones"]
    TOOLS --> LAB
    S --> DB[("SQLite · datos del usuario")]
    API --> DB
    S --> OUT["Pizarra, tarjetas y segmentos de voz"]
    OUT --> M["Node + KaTeX · MathML"]
    OUT --> T["Gestor de voz · Fish, Google, Piper o sistema"]
    M --> UI
    T -->|"Audio entregado por la sesión"| UI
```

En Windows, `iniciar.cmd` invoca PowerShell. El iniciador prepara el entorno Python y las dependencias de Node con archivos de versiones fijadas. El lanzador de Python arranca o reutiliza llama.cpp cuando se configura inferencia local, y sirve FastAPI con Uvicorn. La configuración de referencia carga Qwen2.5-VL-3B-Instruct cuantizado en Q4_K_M y un proyector visual Q8_0. Texto y visión pueden competir por la misma CPU. Node interviene al convertir fórmulas. El navegador recibe HTML, CSS y módulos JavaScript del servidor. [Arranque](iniciar.ps1) · [Lanzador](app/launch.py) · [Modelos](app/assets.py) · [Dependencias](requirements.txt) · [Licencias y referencias](THIRD_PARTY.md)

## Cómo transcurre una conversación

1. **Entrada y turno.** La escritura llega directamente por WebSocket. Para la voz, un AudioWorklet envía PCM mono de 16 kHz en bloques de 512 muestras, equivalentes a 32 ms. El detector Silero integrado mediante Pipecat abre el turno tras unos 128 ms de voz, conserva audio previo y lo cierra tras unos 640 ms de silencio. El límite es de 45 s. Vosk transcribe la intervención cerrada en el PC. La configuración también admite un servicio compatible de transcripción. [Audio del navegador](app/static/pcm.js) · [Detector](app/voice.py) · [Proveedores](app/providers.py)

2. **Interpretación.** Cada WebSocket tiene una instancia de `Session` con el turno, la generación, el historial reciente, la tarjeta activa y la ecuación visible. La transcripción y el texto escrito entran al mismo método. Primero se reconocen comandos directos, planes de herramientas y anotaciones explícitas de aprendizaje. Para una pregunta, se clasifica idioma, disciplina, nivel pedagógico y necesidad de memoria, cálculo, tarjetas o simulación. Así, «¿qué significa este término?» puede incorporar la ecuación que el usuario está mirando. [Sesión](app/session.py) · [Clasificación](app/cognitive/pedagogy.py) · [Comandos](app/cognitive/commands.py)

3. **Cálculo o generación.** Para problemas reconocidos, el orquestador consulta el motor científico. Para preguntas abiertas, el motor de razonamiento prepara instrucciones de identidad, contexto reciente y plan pedagógico. La personalidad de científico paisa, con voseo y una visión de evolución humana inspirada en Viktor, se implementa mediante instrucciones y reglas de interacción. El modelo elegido puede emitir texto progresivo y, en la ruta Gemini, solicitudes de herramientas. [Orquestador](app/cognitive/orchestrator.py) · [Personalidad](app/cognitive/personality.py) · [Razonamiento](app/cognitive/reasoning.py)

4. **Respuesta y reproducción.** El servidor construye texto de pantalla y texto hablado. Según el turno, añade pasos, ecuaciones, definiciones, evidencia de validación, metadatos del proveedor y una especificación de laboratorio. En conversación libre puede empezar a sintetizar al recibir frases completas. En explicaciones vincula segmentos de voz con pasos y ecuaciones. El navegador sincroniza los subtítulos y la pizarra con la reproducción. Una nueva intervención o el botón de interrupción cancelan el trabajo del turno y descartan el audio pendiente mediante identificadores de generación en cliente y servidor. [Contrato de respuesta](app/cognitive/schema.py) · [Segmentación](app/blocks.py) · [Síntesis](app/cognitive/speech.py) · [Reproductor](app/static/player.js)

## Modelos, voz y datos que pueden salir del PC

El enrutador admite los modos `auto`, `local`, `gemini` y `advanced`. Para elegir proveedor considera la configuración, la privacidad de la sesión, la disponibilidad y los presupuestos diarios y mensuales. Puede rotar entre modelos Gemini, suspender temporalmente un proveedor tras fallos y continuar con el motor local. Registra latencia, tokens y coste **estimado**. Los campos básicos `chat=local` y `vision=local` identifican los adaptadores configurados. El estado cognitivo y los metadatos del turno indican qué ruta se eligió. [Enrutador](app/cognitive/llm_adapter.py) · [Configuración](app/config.py)

La cadena de voz se decide por separado. Fish entrega PCM progresivo. El gestor también integra Google Cloud TTS si tiene credenciales propias, Piper local con un modelo ONNX, síntesis del sistema operativo y un endpoint compatible según la configuración. Si la voz del servidor falla, el cliente puede intentar el sintetizador disponible en el navegador. El diagnóstico de un proveedor, el primer paquete de audio y su reproducción efectiva son tres observaciones diferentes. [Fish](app/fish.py) · [Gestor de TTS](app/tts_manager.py) · [Cliente](app/static/app.js)

La escucha HTTP de SERAPH y del motor local está restringida a loopback. El servidor comprueba host y origen del navegador y lee las credenciales de variables de entorno o de `.env`. **Para datos personales importa qué camino toma cada petición.** Gemini puede recibir la pregunta, el historial seleccionado y, según la opción de privacidad, parte del perfil. En esta inspección el envío de perfil estaba habilitado. Desactivar esa opción excluye la porción personal del perfil preparada para Gemini. El historial y las coincidencias de aprendizaje tienen su propia lógica de selección. La síntesis remota recibe el texto que se va a pronunciar. El selector privado del WebSocket afecta al razonamiento de esa sesión. La petición HTTP de cámara y la selección de TTS siguen sus propias rutas. [Servidor HTTP y WebSocket](app/main.py) · [Selección de memoria](app/cognitive/memory.py)

## Interfaz, ojo y cámara

La misma página ofrece Inicio, Tarjetas, Lab y Memoria, con paneles de cámara y ajustes. El ojo utiliza WebGL, una esfera, mallas toroidales, texturas procedurales y prueba de profundidad. El renderizador ajusta la calidad y admite entre siete y nueve anillos. Los nueve representan percepción, memoria, lenguaje, razonamiento lógico, razonamiento matemático, conocimiento científico, pedagogía, personalidad e integración de respuesta. Sus intensidades provienen de eventos de la aplicación y del audio. Son una representación de actividad para el usuario. [Interfaz](app/static/index.html) · [Geometría](app/static/ophanim.js) · [Materiales](app/static/materials.js) · [Estados de los anillos](app/cognitive/visual_state.py)

La cámara intenta abrir la vista previa al cargar la página si el navegador ofrece acceso. El seguimiento opcional estima movimiento comparando fotogramas localmente. Una orden de captura envía **un JPEG y una pregunta** por HTTP a `/api/vision`. El servidor valida el archivo, aplica el límite de 2 MB y consulta la ruta multimodal con contexto e historial vacíos. La respuesta vuelve como observación visual. Conversar y capturar utilizan canales distintos. **El micrófono de la versión servida arranca apagado.** El botón lo abre por primera vez y el cliente puede retomarlo tras reconectar si ya estaba en uso. La petición anterior de activar ambos al abrir la página queda cumplida solo para la cámara, sujeta a permiso y hardware. [Cámara](app/static/camera.js) · [Activación del micrófono](app/static/app.js) · [Análisis de capturas](app/main.py)

## Matemáticas, pizarra y laboratorio

| Función | Implementación y alcance |
| --- | --- |
| Resolución y comprobación | SymPy realiza cálculo simbólico y Pint comprueba dimensiones. Hay rutas especializadas para determinados problemas de electromagnetismo, ecuaciones diferenciales y vectores. El motor general usa un subproceso cancelable, un máximo de dos trabajos simultáneos y un límite de 12 s por trabajo. |
| Evidencia científica | La respuesta incluye método, estado y advertencias. Una solución reconocida puede tener verificación simbólica. Para texto generado, la auditoría puede detectar contradicciones dimensionales, ofrecer validación parcial o dejar el desarrollo sin verificar. |
| Representación matemática | El servidor conserva el LaTeX original. Node y KaTeX producen MathML para pantalla. El verbalizador propio traduce expresiones, limpia residuos de formato y permite una lectura breve o detallada. La dependencia Speech Rule Engine figura en el proyecto, pero el conversor actual de Node utiliza KaTeX y la ruta de voz usa el verbalizador de Python. |
| Laboratorio | Hay seis simuladores de catálogo, incluidos circuito RLC, oscilador cuántico y péndulo. Los motores genéricos cubren curvas, campos, sistemas de ecuaciones diferenciales, espectros, distribuciones, partículas y escenas espaciales. El servidor reconoce el tema o puede solicitar una especificación declarativa al modelo, valida las expresiones admitidas y calcula los datos con NumPy. El cliente dibuja gráficos SVG o proyecta geometría 3D sobre Canvas 2D. El ojo conserva su renderizador WebGL independiente. |

[Motor científico](app/science.py) · [Trabajador simbólico](app/science_worker.py) · [Auditoría dimensional](app/cognitive/validation.py) · [Representación](app/cognitive/math_repr.py) · [Verbalización](app/cognitive/verbal.py) · [Catálogo](app/cognitive/simulations.py) · [Motor numérico](app/cognitive/viz_engine.py) · [Cliente del laboratorio](app/static/lab.js)

## Memoria, herramientas y robot

La instancia comparte una base SQLite en `%LOCALAPPDATA%\Seraph-PC\data\perfil.sqlite3` con la ruta predeterminada. Nueve tablas guardan la nota de perfil, el aprendizaje, las tarjetas, el perfil estructurado, las conversaciones, las simulaciones, la papelera, el registro de acciones y el consumo de proveedores. Las ediciones de la ficha y del registro de aprendizaje usan revisiones para detectar conflictos. En la conversación persistente, cada actualización ordinaria conserva hasta 40 mensajes anteriores y añade el nuevo par. En la sesión activa, el contexto para el modelo tiene un tope separado de 12 mensajes y normalmente 4.200 caracteres. La recuperación busca palabras en SQLite e incorpora extractos de perfil y aprendizaje, y títulos relevantes. La personalización se produce al construir el contexto de cada consulta. [Persistencia](app/storage.py) · [Memoria de sesión](app/cognitive/memory.py)

El registro de herramientas acepta planes reconocidos localmente y llamadas de función del modelo. Entre las operaciones están abrir una conversación, guardar una tarjeta, modificar una simulación, cambiar la voz y pedir una captura. El registro deduplica identificadores de ejecución, clasifica permisos, exige confirmación para lo que marca como destructivo y guarda un resumen de las acciones. Es **automatización de la aplicación dentro de un turno del usuario**. En el límite físico, `Movimiento.solicitar_pose` e `Iniciativa.proponer` son contratos de Python pendientes de implementación. Reachy Mini figura como referencia de diseño. El proyecto incluye un lanzador para Chromium en modo quiosco en Raspberry Pi 5. Su presencia acredita preparación de despliegue, y el equipo inspeccionado fue el PC Windows. [Herramientas](app/tools.py) · [Contratos robóticos](app/ports.py) · [Quiosco](scripts/kiosk-rpi5.sh)

## Observabilidad y alcance de la revisión

`etapas.jsonl` registra hora UTC, turno, etapa, duración, resultado y detalle, con rotación de archivos. La API expone estado de arranque, motores, voz, herramientas y métricas. Se pueden distinguir transcripción, espera del modelo, producción del primer audio, reproducción y rendimiento gráfico. La aplicación conserva trazas recientes en memoria y consumo estimado en SQLite. Los estados de proveedor y la última simulación tienen alcance compartido, mientras que el turno y la cola de voz viven en cada sesión. Esta distinción importa cuando se abren varias pestañas. [Telemetría](app/telemetry.py) · [Rutas de diagnóstico](app/main.py)

Durante esta revisión se consultaron los servicios locales, se cotejaron cuatro archivos servidos y **pasaron ocho pruebas seleccionadas**. Cubrieron persistencia en una base temporal, segmentación, aritmética dictada, decisión pedagógica, sincronización de voz y ecuación, limpieza de LaTeX para voz, actualización de parámetros y motores de simulación. La revisión dejó fuera la prueba física de micrófono, cámara y altavoces, una nueva generación remota con Gemini o Fish, la batería completa y el despliegue en Raspberry Pi. El README principal conserva información de la primera entrega, especialmente sobre voz, memoria y proveedores. [Pruebas de almacenamiento](tests/test_lab.py) · [Pruebas de cálculo](tests/test_science.py) · [Pruebas de pizarra y laboratorio](tests/test_natural_board_lab.py)
