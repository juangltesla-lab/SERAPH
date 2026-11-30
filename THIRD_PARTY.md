# Referencias y dependencias

SERAPH implementa su interfaz y sus adaptadores en código propio. De la referencia de Pipecat se consultaron la arquitectura de voz y la API pública de Silero. De Reachy Mini se consultaron las instrucciones de desarrollo, la organización de la personalidad y la captura puntual de cámara. Los archivos del escritorio se conservaron intactos.

| Referencia consultada | SHA-256 del ZIP | Aviso incluido |
| --- | --- | --- |
| pipecat-main.zip | 4226e46c30f9f39a1a8f6679df6bb37fbcf6389698bbf7ecdf6e1bd49471bebd | [Pipecat, BSD-2-Clause](licenses/Pipecat-BSD-2-Clause.txt) |
| reachy_mini_conversation_app-main.zip | 84ac744666b07f82f2d112e13b14247248c6fc82bca43e9939fff9e73571ef93 | [Reachy Mini, Apache-2.0](licenses/Reachy-Apache-2.0.txt) |

Pipecat se instala desde PyPI como dependencia. npm y pip conservan las licencias distribuidas en los paquetes, incluidas las de KaTeX y Speech Rule Engine. El instalador descarga los componentes locales publicados por sus autores y conserva los archivos de sus distribuciones. Los pesos y ejecutables descargados se almacenan fuera del proyecto.

- Motor de inferencia [llama.cpp, distribución b12651](https://github.com/ggml-org/llama.cpp/releases/tag/b12651) y [aviso MIT](licenses/llama.cpp-MIT.txt).
- Pesos y proyector [GGUF de Qwen2.5-VL-3B-Instruct](https://huggingface.co/ggml-org/Qwen2.5-VL-3B-Instruct-GGUF) y [Qwen Research License Agreement](licenses/Qwen2.5-VL-3B.txt).
- Reconocimiento de voz [modelo español de Vosk y licencia publicada](https://alphacephei.com/vosk/models).
- El banco HIL usa MuJoCo para simular y renderizar la planta, y pySerial para el transporte USB. Se instalan desde PyPI con sus avisos de licencia. El ejemplo para ESP32 requiere ArduinoJson 7 en el entorno Arduino. [MuJoCo (Apache-2.0)](https://github.com/google-deepmind/mujoco), [pySerial (BSD-3-Clause)](https://github.com/pyserial/pyserial), [ArduinoJson (MIT)](https://github.com/bblanchon/ArduinoJson).

