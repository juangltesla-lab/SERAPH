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

## Instalación rápida

Para conocer la configuración del portátil, la pizarra de cálculo y las pruebas de desarrollo, consulta la [guía de contexto técnico](CONTEXTO_PORTATIL.md).

### Windows PC
1. Copia `.env.example` a `.env` y agrega tus claves (`GEMINI_API_KEY`, `FISH_API_KEY`, etc.).
2. Ejecuta `.\iniciar.ps1` o arranca con `uvicorn app.main:app --host 127.0.0.1 --port 8765`.
3. Abre `http://127.0.0.1:8765/`.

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
