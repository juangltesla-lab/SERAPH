# SERAPH para PC

El banco de robótica está en **Lab → Robótica HIL**. Incluye un cuadrúpedo con dinámica de contacto, cámaras virtuales y un enlace USB para controladores físicos. [Guía del banco en seco](SERAPH-HIL.md)

SERAPH es un asistente de ciencias exactas, naturales e ingenierías. Conversa en español, usa voseo y humor paisas, y toma de Viktor de *Arcane* la ambición de superar límites humanos mediante ciencia e ingeniería. Su personalidad está en `app/identity.py`. La primera versión responde cuando escribís, hablás con el micrófono activado o pedís analizar una captura.

## Iniciar en este equipo

1. Hacé doble clic en **iniciar.cmd**. Se abre una consola que carga el modelo y luego abre la interfaz en el navegador. También podés entrar en [SERAPH local](http://127.0.0.1:8765).
2. Escribí una pregunta y presioná **Enter**. **Mayús + Enter** inserta otra línea. Para escuchar las respuestas escritas, marcá la casilla de lectura en voz alta.
3. Para conversar por voz, pulsá **Activar micrófono** y concedé el permiso al navegador. Una pausa de unos 640 ms cierra el turno. Podés hablar durante la respuesta o pulsar **Interrumpir** para cortar la reproducción y descartar el audio pendiente.
4. Para analizar una imagen, pulsá **Encender cámara**, encuadrá el objeto, escribí qué querés averiguar y pulsá **Capturar y analizar**. La vista previa es local. Cada pulsación envía un JPEG y su pregunta al proveedor de visión. El resultado aparece junto a la cámara.
5. En **Memoria**, escribí qué debe recordar SERAPH y pulsá **Guardar ficha**. Para borrarla, guardá el campo vacío. **Ctrl+C** en la consola cierra SERAPH y el proceso del modelo.

Los componentes locales ya están instalados en este PC. Para usarlo en otro Windows x64 hacen falta Python 3.12 x64, Node.js 22.12 o posterior con npm, curl de Windows y una voz española de escritorio para la síntesis local. El iniciador reconoce Python del lanzador `py`, del runtime de Codex o del PATH. La primera instalación requiere internet para descargar dependencias y unos 2,84 GB de motor y modelos. Los archivos de modelo se verifican con SHA-256. Después, los cuatro proveedores predeterminados funcionan en el PC sin cuenta ni clave. El servidor web y llama.cpp escuchan en loopback.

## Proveedores y datos

Copiá `.env.example` a `.env`, elegí los proveedores y reiniciá SERAPH. La configuración predeterminada ya funciona sin crear ese archivo. Podés cambiar una etapa y mantener las otras locales.

| Etapa | Predeterminado | Opción `compatible` |
| --- | --- | --- |
| Texto | Qwen2.5-VL-3B-Instruct Q4_K_M en llama.cpp, CPU | Endpoint `/chat/completions` con `messages` |
| Visión | Mismo modelo con su proyector visual | Endpoint `/chat/completions` que acepte contenido `image_url` con JPEG en una URL de datos |
| Reconocimiento | Vosk español pequeño 0.42, después del detector de voz Silero de Pipecat 1.17.0 | Endpoint `/audio/transcriptions`, archivo WAV por multipart y respuesta JSON con `text` |
| Síntesis | Voz española de Windows mediante System.Speech | Endpoint `/audio/speech` con respuesta de audio MP3 |

Por ejemplo, para usar un modelo externo solo en el chat, configurá `SERAPH_CHAT_PROVIDER=compatible`, `SERAPH_CHAT_URL` (URL base, normalmente terminada en `/v1`), `SERAPH_CHAT_MODEL` y `SERAPH_CHAT_KEY`. Los prefijos equivalentes son `SERAPH_VISION_`, `SERAPH_STT_` y `SERAPH_TTS_`. Para síntesis elegí un modelo y una voz que tu servidor admita. `OPENAI_API_KEY` solo se usa como valor alternativo en la URL oficial de OpenAI. Los selectores, las URLs y las claves se leen en el servidor. Una incidencia del proveedor se muestra como error.

La ficha es única para el usuario de este PC y se guarda en `%LOCALAPPDATA%\Seraph-PC\data\perfil.sqlite3`. El modelo recibe la ficha actual en cada consulta de texto o visión. Si dos pestañas editan la misma revisión, la segunda recibe un aviso de conflicto. Los últimos intercambios de chat viven en la conexión actual. Al reconectar empieza un contexto nuevo. Con proveedores externos, la etapa elegida recibe el contenido necesario para resolver su petición.

El runtime está en `%LOCALAPPDATA%\Seraph-PC\runtime-v1`, y los pesos y el ejecutable del modelo se guardan junto a él. `SERAPH_HOME` permite cambiar la raíz de modelos y datos, y `SERAPH_RUNTIME` en el entorno de PowerShell cambia el destino del runtime. Los puertos predeterminados son 8765 para la web y 8091 para llama.cpp. Las demás opciones están en `.env.example`.

## Voz, fórmulas y diagnóstico

El navegador entrega bloques PCM mono de 32 ms a 16 kHz por WebSocket. Pipecat ejecuta Silero en CPU. SERAPH conserva audio previo al inicio detectado para recuperar la primera sílaba. Al detectar que volvés a hablar, cancela la tarea anterior y cambia el identificador de turno. El navegador detiene la fuente de audio activa y descarta los segmentos y decodificaciones de turnos anteriores. Hay un límite de 45 segundos por intervención.

La cámara usa una petición HTTP independiente del canal de audio. Al hacer una captura, el navegador limita el lado mayor del JPEG a 448 píxeles con visión local y 960 con visión externa. Para examinar etiquetas pequeñas podés aumentar `SERAPH_CAMERA_EDGE` hasta 1920 y reiniciar. En modo local, las inferencias de texto y visión comparten CPU y pueden tardar más si coinciden.

El modelo recibe instrucciones de delimitar las fórmulas con `\(…\)` o `\[…\]`. También se reconocen `$…$` y `$$…$$`. KaTeX genera MathML para la pantalla y Speech Rule Engine lee ese mismo árbol en español para el sintetizador. **Ver LaTeX y lectura** permite inspeccionar el original y el texto hablado. Si una macro no admite una lectura fiable, se muestra la fuente con un aviso y se omite la síntesis de esa respuesta.

Los estados **Escuchando**, **Procesando**, **Hablando** y **Error** aparecen junto a la conversación. **Hablando** empieza cuando el navegador inicia la reproducción. La cámara informa su actividad en su propio panel.

Para seguir las mediciones en otra consola de PowerShell:

```powershell
Get-Content "$env:LOCALAPPDATA\Seraph-PC\data\etapas.jsonl" -Tail 20 -Wait
```

Cada línea incluye la hora UTC, el identificador del turno, la etapa, el tiempo en milisegundos y el resultado. Hay medidas de VAD, transcripción, lectura de memoria, modelo, matemáticas, síntesis, reproducción y captura. Los eventos de reproducción indican tiempo desde el inicio del turno. El registro rota a 2 MB y conserva tres copias. Los contenidos de la ficha, mensajes, audio e imágenes quedan fuera del registro de etapas.

En un ensayo con Edge en este Ryzen, una respuesta sobre la ley de Ohm tardó **10,7 s en el modelo**, **1,1 s en la conversión matemática** y **1,1 s en síntesis**. Una captura de cámara virtual tardó **64,3 s en inferencia visual** con el tope inicial de 960 píxeles. Otro turno con el tope final de 448 píxeles tardó **38,3 s**. Son observaciones de turnos individuales con respuestas distintas. La longitud de la respuesta, la imagen y la carga de CPU influyen en los tiempos.

## Verificación de la entrega

Equipo inspeccionado el 23 de noviembre de 2026. Windows 10 Pro x64 (19045), AMD Ryzen 3 3200G de cuatro núcleos, Radeon Vega 8, 17,9 GiB de RAM visibles y unos 8,4 GiB libres al iniciar. Se usaron Python 3.12.14 x64, Node.js 24.16.0, Pipecat 1.17.0 y la voz Microsoft Sabina Desktop (es-MX). Se inspeccionaron los dos ZIP del escritorio, incluidos sus archivos de instrucciones, contribución y licencia. Las versiones comprobadas se conservan en `requirements-pc.lock` y `package-lock.json`.

| Etapa | Evidencia obtenida en este PC | Pendiente |
| --- | --- | --- |
| Texto | El modelo local respondió a una suma por WebSocket. Edge mostró la conversación, la fórmula de la ley de Ohm y el estado de procesamiento. | Calidad de respuestas en un conjunto amplio de problemas científicos. |
| Voz | Un WAV sintetizado pasó por el detector de Pipecat y Vosk. Se transcribió «cuánto es dos más dos». El modelo respondió y SAPI generó audio. En Edge, con salida silenciada, una nueva frase interrumpió la reproducción activa. También funcionó el botón de interrupción. | Micrófono, altavoces, volumen, eco y sensibilidad en la sala real. |
| Cámara | El modelo identificó como rojo el cuadrado de un JPEG generado. En Edge se verificó que la cámara virtual muestra vista previa y solo envía la foto al pulsar el botón, mientras el micrófono continúa escuchando. | Permiso, encuadre, luz y resolución de una cámara física. |
| Matemáticas | Se comprobó una fracción con raíz anidada en MathML, lectura española y síntesis WAV. Una macro desconocida conservó su fuente y mostró un aviso. | Pronunciación percibida de notaciones especializadas. |
| Memoria | SQLite conservó la ficha al reabrir la base. Se verificaron edición, vaciado y conflicto entre revisiones. El modelo recuperó «Jacinta» de una ficha temporal en una conexión nueva. | |
| Proveedores externos | Pruebas de contrato aisladas verificaron solicitudes, formatos, autenticación y tratamiento de un HTTP 401. | Llamadas con credenciales reales, cuotas y disponibilidad del modelo elegido. |

Para repetir las ocho pruebas de componentes y las cinco etapas con modelos reales, dejá abierto SERAPH con su configuración local y ejecutá desde la carpeta del proyecto:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\iniciar.ps1 -Verificar
```

La verificación crea un servidor de prueba con ficha temporal. Genera su propio audio y una figura de color. El código de prueba vive en `tests/`. Los dobles de proveedor se usan exclusivamente en las pruebas de contrato y cancelación. Para completar la prueba física, activá el micrófono, preguntá por una fórmula e interrumpí a SERAPH a mitad de frase. Después encendé la cámara y pedile analizar un objeto que tengas delante.

## Extensiones y referencias

`app/ports.py` define los contratos para un futuro controlador de movimiento y un posible proveedor de propuestas. En esta versión carecen de implementación y registro en el servidor. La aplicación solo inicia las acciones de conversación y captura que solicita el usuario.

- [Pipecat y detección de turnos](https://docs.pipecat.ai/pipecat/learn/speech-input) · [Distribución de Pipecat](https://pypi.org/project/pipecat-ai/1.17.0/).
- [Reachy Mini Conversation App](https://github.com/pollen-robotics/reachy_mini_conversation_app) · [llama.cpp](https://github.com/ggml-org/llama.cpp) · [modelo visual](https://huggingface.co/ggml-org/Qwen2.5-VL-3B-Instruct-GGUF) · [Vosk](https://alphacephei.com/vosk/models).
- [API de KaTeX](https://katex.org/docs/api) · [Speech Rule Engine](https://github.com/Speech-Rule-Engine/speech-rule-engine).
- [Visión](https://developers.openai.com/api/docs/guides/images-vision) · [Transcripción](https://developers.openai.com/api/docs/guides/speech-to-text) · [Compatibilidad de síntesis de OpenAI](https://developers.openai.com/api/docs/guides/text-to-speech).
- [Procedencia y avisos de licencia](THIRD_PARTY.md).

