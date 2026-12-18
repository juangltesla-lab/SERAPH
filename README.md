# SERAPH DROID

**Asistente de inteligencia artificial para aprender, experimentar y explorar la ciencia.**

SERAPH es un proyecto de ingeniería que busca reunir en una sola plataforma un asistente conversacional, un laboratorio científico interactivo y un observatorio astronómico digital. Su objetivo es hacer que las matemáticas, la física y el análisis de datos sean más accesibles, visuales y prácticos.

En lugar de limitarse a responder preguntas, SERAPH busca acompañar al usuario durante el aprendizaje y la investigación: explicar conceptos, representar ecuaciones, explorar simulaciones y trabajar con datos científicos mediante una interfaz interactiva y comandos de voz.

> **Estado del proyecto:** prototipo en desarrollo activo. Esta versión del repositorio es un punto de partida para la colaboración; algunas capacidades son experimentales y requieren pruebas adicionales.

## ¿Qué podemos hacer con SERAPH?

| Área | Aplicación |
| --- | --- |
| Matemáticas | Explorar funciones, límites, transformaciones y conceptos de cálculo mediante una pizarra interactiva. |
| Física e ingeniería | Experimentar con modelos físicos y simulaciones, incluyendo mecánica de fluidos y robótica HIL (hardware-in-the-loop). |
| Astronomía | Explorar el cielo, consultar catálogos astronómicos y trabajar con imágenes y datos espectrales de misiones como SPHEREx, JWST y Gaia, según la disponibilidad de los servicios. |
| Análisis científico | Utilizar Kronox para composición de imágenes, comparación espectral, análisis de similitud y diferencias temporales. |
| Interacción con IA | Combinar conversación por voz, memoria persistente y herramientas científicas dentro de una misma interfaz. |

## Visión y colaboración

SERAPH está pensado para estudiantes, docentes y equipos interesados en física, ingeniería, astronomía e inteligencia artificial aplicada. Su visión a largo plazo es evolucionar desde un laboratorio digital hacia un asistente robótico científico, con Raspberry Pi 5 como plataforma de hardware objetivo.

Para esta etapa del hackathon, el repositorio sirve como base para explorar la arquitectura, identificar oportunidades de mejora y construir una demostración reproducible en equipo. La prioridad es integrar y validar las capacidades existentes antes de ampliar el alcance del prototipo.

## Arquitectura de esta versión

### Mapa del código

El servidor [FastAPI](app/main.py) recibe mensajes por WebSocket en `/ws`. La [sesión](app/session.py) coordina las entradas de voz y texto, el contexto de la conversación y las acciones que se envían a la interfaz. Para seguir una petición de principio a fin, se puede empezar por estas rutas.

| Componente | Responsabilidad y puntos de entrada |
| --- | --- |
| Escritorio | [Aplicación](app/desktop/app_desktop.py), [servicio local](app/desktop/runtime.py) y [disposición de ventanas](app/desktop/workspace.py) en Windows. |
| Voz y lenguaje | [Proveedores](app/providers.py), [comparación de transcripciones](app/cognitive/speech_hypotheses.py) y [reconciliación del dictado](app/cognitive/stt_reconciler.py). La [inferencia local](app/cognitive/local_reasoning.py) requiere el motor y los pesos instalados. |
| Planificación y ejecución | El [planificador](app/cognitive/semantic_planner.py) interpreta la petición en contexto. El [motor ejecutivo](app/cognitive/executive_engine.py) gestiona pasos, dependencias y resultados con el [registro de herramientas](app/tools.py). |
| Laboratorio | El [motor científico](app/cognitive/scientific_runtime.py) y el [compilador de escenas](app/cognitive/scientific_scene.py) preparan los modelos. La interfaz gestiona el [laboratorio](app/static/lab.js) y la [vista 3D](app/static/sim3d_stage.js). |
| Neural Archive | El [motor del archivo](app/neural_archive/engine.py) gestiona la bóveda. Las [herramientas](app/neural_archive/tools.py) conectan las acciones de la sesión con el [complemento Ophanim para Obsidian](obsidian-plugin/seraph-ophanim/). |

Los [casos de voz y planificación](tests/test_spoken_plans.py) y las [pruebas de ejecución](tests/test_grounded_execution.py) documentan ejemplos reproducibles. Algunas pruebas simulan las confirmaciones de la interfaz. Para verificar el enfoque de ventanas y el micrófono se requiere una sesión de escritorio con los dispositivos y las aplicaciones correspondientes.

### Servicios e integraciones

SERAPH DROID es un asistente científico multimodal con núcleo visual de 9 anillos, arquitectura cognitiva híbrida (**Gemini** principal + **Ollama** local de respaldo), síntesis vocal prioritaria (**Fish Audio** → **Google Cloud** → **Piper** local), memoria persistente SQLite, laboratorio interactivo determinista (física, matemáticas, **Mecánica de Fluidos 1D + Navier–Stokes 2D**, robótica HIL) y **Observatorio Astronómico Integrado** (**Aladin Lite v3.9.4**, **STScI MAST JWST/Hubble**, **NASA/IPAC IRSA SPHEREx**, **ESA Gaia DR3**, **CDS Sesame/SIMBAD/VizieR CfA**, **NASA Exoplanet Archive**, **NASA/JPL Horizons** y motor científico **Kronox**).

## Detalles técnicos

- **Orquestación de tareas compuestas y ciclo multi-ronda de herramientas:** descompone órdenes múltiples en subtareas con estados explícitos (`PENDING`, `RUNNING`, `COMPLETED`, `FAILED`, `BLOCKED`, `CANCELLED`), sin abandonar subtareas ante preámbulos del modelo ni bloquear tareas independientes.
- **Registro dinámico de capacidades (`/api/capabilities`):** informa en tiempo real sobre herramientas activas, estado del observatorio Aladin Lite, salud de servicios astronómicos y librerías científicas.
- **Normalización científica determinista en español y renderizado KaTeX MathML:** convierte coordenadas (`12.45313°`, `−20° 50′ 13.7″`, `22 h 29 min 38.55 s`), notación científica (`3 × 10⁸ m/s`, `6.67430 × 10⁻¹¹`), líneas espectrales (`Hα`, `[O III]`) y ecuaciones tensoriales/cuánticas sin corrupción ordinal ni LaTeX crudo.
- **Observatorio bidireccional Aladin Lite v3.9.4 (LGPL-3.0):** sincronización continua de centro ICRS, FoV, puntero y selección explícita; relevamientos reales vía **NASA/IPAC IRSA HiPS** (`DSS2`, `2MASS NIR`, `AllWISE MIR`, `SPHEREx 102 ch`); selección de fuentes/regiones, regla angular, superposición Gaia DR3 y pantalla completa.
- **Motor científico Kronox / SPHEREx (NumPy puro, sin PyTorch ni pickle inseguro):**
  - Cubo calibrado SPHEREx D1–D6 (auditoría explícita de los 102 canales LVF y canales frontera 51–52).
  - Compositor RGB no destructivo (bandas R/G/B, escalas `linear/log/asinh/sqrt`, percentiles, brillo/contraste e histogramas).
  - Motor latente **E1** con 4 subespacios (`64D`, `32D SED`, `24D Morf`, `8D Flujo`) y 4 modos (`Similitud coseno`, `K-NN 2–10`, `Sorpresa`, `PCA RGB`), más auditoría cuantitativa del autoencoder `float16` recuperado frente a PCA y coseno crudo (`/api/astro/kronox/benchmark`).
  - Motor temporal **E2** (modos A/B/C, diferencias multiépoca FITS con propagación de incertidumbre y metadatos `temporal-v1`).
  - 10 posiciones λ de referencia etiquetadas honestamente como no confirmatorias y exportación reproducible (`JSON`, `CSV`, `Markdown`).

## Instalación y primer arranque

Para la demostración del hackathon recomendamos **Windows de 64 bits**. No necesitas una Raspberry Pi ni componentes robóticos para explorar la interfaz y los laboratorios digitales.

### 1. Requisitos previos (Windows)

Instala estos programas si aún no los tienes:

| Programa | Versión / enlace |
| --- | --- |
| Git | [Descargar Git](https://git-scm.com/downloads) |
| Python | [Python 3.12 de 64 bits](https://www.python.org/downloads/) |
| Node.js | [22.12 o posterior, con npm](https://nodejs.org/en/download) |
| Navegador | Chrome o Edge |

Durante la instalación de Python, habilita la opción de agregar Python al PATH. Después de instalar las herramientas, abre una nueva ventana de PowerShell y comprueba:

```powershell
git --version
py -3.12 --version
node --version
npm --version
```

Si no tienes el lanzador `py`, el script también puede detectar Python 3.12 x64 disponible en el PATH. El primer arranque requiere Internet y espacio libre para las dependencias y los modelos; la documentación del portátil estima unos 2,8 GB solo para los modelos de visión y razonamiento.

### 2. Descargar SERAPH

Desde PowerShell, ejecuta:

```powershell
git clone https://github.com/juangltesla-lab/SERAPH.git
cd SERAPH
```

También puedes descargar el ZIP desde **Code → Download ZIP**, descomprimirlo y abrir una terminal en la carpeta que contiene `iniciar.cmd`.

### 3. Configurar la inteligencia artificial y la voz

Desde la raíz del proyecto:

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
notepad .env
```

Completa los valores que correspondan a tus proveedores, conservando el resto de la plantilla:

```dotenv
GEMINI_API_KEY=
FISH_API_KEY=
GOOGLE_TTS_API_KEY=
```

- **Gemini:** introduce tu propia clave de [Google AI Studio](https://aistudio.google.com/apikey) para el razonamiento en la nube.
- **Fish Audio / Google TTS:** configura las credenciales del proveedor de voz que vayas a utilizar. Son servicios opcionales según la configuración; el proyecto contempla voz local Piper como respaldo.
- El proyecto también incluye alternativas locales de razonamiento; su disponibilidad y rendimiento dependen de los modelos descargados y del equipo.

Guarda el archivo y ciérralo. Nunca compartas tus claves ni subas el archivo `.env` a Git. No necesitas las credenciales privadas del creador para ejecutar tu propia copia.

### 4. Ejecutar SERAPH

En PowerShell, desde la misma carpeta:

```powershell
.\iniciar.cmd
```

También puedes abrir `iniciar.cmd` con doble clic desde el explorador de archivos. El lanzador prepara automáticamente el entorno Python, las dependencias npm y los recursos de voz; el arranque puede descargar modelos adicionales si hacen falta.

Cuando la terminal indique que el servidor está disponible, abre:

**[http://127.0.0.1:8765/](http://127.0.0.1:8765/)**

Mantén abierta la terminal mientras utilizas SERAPH. Permite el acceso al micrófono y la cámara si vas a probar esas funciones. Si el navegador bloquea el audio, haz clic en la página para habilitar la reproducción.

Para detener el servidor, presiona `Ctrl+C` en la terminal. Para volver a abrirlo, ejecuta de nuevo `.\iniciar.cmd`.

### 5. Primera prueba para el equipo

1. Abre la interfaz de SERAPH y comprueba que carga correctamente.
2. Entra en **Lab → Cálculo** y escribe `x^3-3*x`.
3. Explora la gráfica y sus controles. La pendiente debe ser cero en x = 1 y −3 en x = 0.
4. Prueba una pregunta por texto y, después, por voz si el micrófono y los proveedores están configurados.
5. Abre el observatorio para explorar las herramientas astronómicas disponibles; los servicios remotos requieren conexión.

Esta prueba permite comprobar la interfaz, el cálculo y la comunicación por separado. No implica que todas las funciones experimentales estén validadas.

### Solución de problemas

| Problema | Qué revisar |
| --- | --- |
| Python o Node.js no se reconocen | Instala las versiones indicadas y abre una terminal nueva. |
| El primer inicio tarda | Comprueba la conexión y deja que finalicen las descargas de dependencias y modelos. |
| No responde la IA | Comprueba la clave del proveedor, su cuota y la conexión; reinicia SERAPH después de modificar `.env`. |
| No se escucha la voz | Revisa el volumen, la configuración del proveedor y los permisos de reproducción del navegador. |
| Puerto 8765 ocupado | Cierra la instancia anterior o configura otro `SERAPH_PORT` en `.env` y abre la URL correspondiente. |

Para detalles de desarrollo, pruebas y configuración del portátil, consulta la [guía de contexto técnico](CONTEXTO_PORTATIL.md). Para conocer la integración robótica, consulta [SERAPH-HIL.md](SERAPH-HIL.md).

### Raspberry Pi 5 (8 GB ARM64 · Linux)
> **Nota de verificación:** Los scripts de instalación y despliegue ARM64 están preparados para Raspberry Pi 5 sin dependencias pesadas (sin PyTorch, sin `scipy` obligatorio, caché FITS limitada a 15 MB), y requieren validación final directa sobre el hardware físico Raspberry Pi 5.

```bash
cp .env.example .env
# Edita .env con tus claves locales (nunca las subas a Git)
chmod +x scripts/install_rpi5.sh scripts/start_seraph_rpi5.sh
./scripts/install_rpi5.sh
./scripts/start_seraph_rpi5.sh
```

Para autoarranque en Raspberry Pi 5 con pantalla táctil de 5":
- Unidad systemd de usuario: `deploy/seraph.service`
- Lanzador kiosko Chromium: `deploy/seraph-kiosk.desktop`

## Seguridad y licencias
- **Nunca** incluyas `.env`, bases SQLite locales, cachés ni archivos FITS pesados en commits de Git (ver `.gitignore`).
- **Aladin Lite v3.9.4** se sirve localmente bajo licencia **LGPL-3.0-or-later** (`app/static/vendor/aladin/LICENSE`).
- **KaTeX** se ejecuta localmente bajo licencia **MIT**.
