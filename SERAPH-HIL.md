# Banco SERAPH-HIL

Un controlador ejecuta su programa y ordena posiciones de articulación. MuJoCo calcula el par aplicado, la respuesta de los cuerpos rígidos, los contactos con el suelo y la siguiente observación. En modo USB, esa observación regresa a la placa. El banco sirve para depurar percepción, decisiones, unidades, sentido de los ejes y tiempos del firmware antes de disponer del chasis.

## Probarlo en el PC

1. Iniciá esta versión con **iniciar.cmd** y abrí **Lab → Robótica HIL**. El iniciador instala las dependencias del proyecto. Si tenías abierto un servidor de una versión anterior, usá el iniciador actualizado.
2. Elegí **Controlador por software → Iniciar banco**. Las cámaras exterior y frontal muestran la misma planta desde dos posiciones. La fuente turquesa produce dos niveles acústicos relativos según la distancia a los oídos. Las patas siguen una secuencia de marcha y el cuello responde a la diferencia entre ambos niveles. La barrera naranja interrumpe el rayo frontal. Al llegar a 35 cm, el controlador ordena reposo, enciende el indicador virtual y emite una frase. La orden de marcha puede reanudarse por encima de 45 cm.
3. **Leer mensajes con la voz del navegador** permite oír las frases del controlador si el sistema dispone de síntesis de voz. También aparecen en texto. **Detener** libera el banco. Salir del Lab o cerrar la conexión detiene la sesión. Una nueva sesión vuelve al origen.
4. Para las pruebas de componentes en este PC, ejecutá desde la carpeta del proyecto:

```powershell
& "$env:LOCALAPPDATA\Seraph-PC\runtime-v1\python\Scripts\python.exe" -m unittest -v tests.test_hil
```

## Pasar a un controlador físico

**ESP32 por USB de datos.** Abrí el [ejemplo de firmware](examples/hil/seraph_bench/seraph_bench.ino) en Arduino IDE, seleccioná la placa exacta, instalá ArduinoJson 7 y cargalo. El puerto USB/CDC o el conversor USB-UART de la placa debe transportar el objeto `Serial` del sketch. Cerrá el monitor serie para liberar el puerto. En SERAPH elegí **Placa física por USB**, actualizá la lista y seleccioná el puerto que corresponde a esa placa. Tras el saludo y la primera respuesta válida debe aparecer **Controlador físico en bucle**, junto con el tiempo de ida y vuelta. Un puerto enumerado también puede ser un puerto base del PC. Su presencia por sí sola no verifica qué equipo hay al otro lado.

El ejemplo de placa ejecuta el cálculo de las articulaciones y decide cuándo detenerse. Podés hacer la primera prueba con el ESP32 conectado por USB, sin drivers ni motores alimentados. Para usar un pulsador, definí `HIL_DIGITAL_INPUT` con un GPIO apto para entrada con pull-up en **tu modelo concreto de placa**. El firmware transmite su lectura como `digital_in`. Mientras la entrada está a nivel bajo, la placa detiene el robot virtual y enciende su indicador. Al soltar el pulsador, reanuda la marcha si el camino está libre. Para otros sensores, el firmware debe leer el componente y transmitir el valor con la unidad especificada.

**Raspberry Pi como controlador.** Conectá ambos extremos mediante un enlace serie de datos compatible y ya configurado, por ejemplo un dispositivo USB CDC gadget en una Pi que lo soporte, o adaptadores USB-UART con niveles eléctricos compatibles. Un cable entre dos puertos USB host no crea ese enlace. En la Pi, con Python 3 y pyserial instalados, copiá el [controlador portátil](app/hil/controller.py) y ejecutá `python3 controller.py --port /dev/ttyGS0`, sustituyendo el nombre por el extremo serie real de tu configuración. En el PC seleccioná el otro extremo. El controlador Python de la Pi no necesita MuJoCo. La pantalla conectada por HDMI a la Pi es su salida de vídeo; el enlace serie lleva las entradas y salidas del control. La interfaz web de esta versión se sirve en el PC por loopback.

## Señales y modelo

Para ver el laboratorio en la pantalla HDMI de la Pi mientras el PC ejecuta la física, podés usar un túnel si **ya tenés acceso SSH al PC**. Desde la Pi ejecutá `ssh -N -L 8877:127.0.0.1:8765 usuario@nombre-del-pc` con los datos de tu equipo y abrí `http://127.0.0.1:8877` en el navegador de la Pi. El enlace USB del controlador es independiente de esta conexión de pantalla. Esta configuración queda pendiente de prueba con una Pi física.

| Origen | Señal y unidad |
| --- | --- |
| Controlador → planta | Nueve consignas en grados, LED booleano y frase opcional. Orden de extremidades: delantera izquierda, delantera derecha, trasera izquierda y trasera derecha, con cadera y rodilla para cada una, y al final el cuello. |
| Planta → controlador | Tiempo simulado en s, distancia frontal en m o `null` si no hay retorno, giróscopo en rad/s y acelerómetro en m/s² en el marco local de la IMU. Niveles relativos izquierdo/derecho de la fuente puntual. Miniatura de cámara frontal de 8 × 6 píxeles en gris cuando el render está disponible, con tiempo propio. |
| Planta → pantalla | Cámaras JPEG 320 × 192, posición del torso en m, ángulo, velocidad, aceleración y par por articulación, contactos y trabajo mecánico positivo acumulado en J. El trabajo suma la parte positiva de la potencia de cada actuador. El consumo eléctrico requiere parámetros de motor/driver o mediciones de tensión y corriente. |
| Placa → pantalla | Mediciones opcionales enviadas por el firmware: `adc_v` (V), `current_a` (A), `distance_m`, `gyro_z_rad_s`, `digital_in` y `mic_rms` (amplitud relativa). Si no se recibe una muestra, la interfaz lo indica. |

El [modelo MJCF](app/hil/quadruped.xml) es un cuadrúpedo de referencia propio, con base libre, gravedad, geometrías de colisión, actuadores de posición con límite de par y piernas de dos eslabones. La pose se integra desde fuerzas y contactos. Para representar tu futuro robot hay que sustituir geometría, masas, inercias, topes, fricción y prestaciones de los servos por las medidas de tu diseño, y contrastar su respuesta en banco. Un motor real girando en el aire aporta datos de funcionamiento en vacío. El esfuerzo del conjunto montado requiere una carga de ensayo o un modelo identificado.

## Contrato SERAPH-HIL/1

USB serie a 115200 baudios, 8N1. Un objeto JSON UTF-8 por línea, terminada en LF. La placa inicia el intercambio con `{"type":"hello","v":1}`. El host entrega `sense` con número `seq` y la placa devuelve `cmd` con `ack` igual al número recibido. El host comprueba antigüedad, orden, finitud y límites de articulación. El ejemplo muestra una respuesta abreviada de la placa:

```json
{"type":"cmd","v":1,"ack":42,"deg":[-25,50,-25,50,-25,50,-25,50,0],"led":false,"measured":{"digital_in":1}}
```

En `sense`, `eye_gray` codifica 48 bytes de luminancia en base64, por filas, con `eye_t_s` en el reloj simulado. Un controlador debe poder funcionar mientras llega la primera imagen. El controlador de referencia usa el telémetro y los niveles acústicos. El audio virtual es un modelo de intensidad, sin forma de onda, reverberación ni simulación electrónica SPICE. La emisión de voz es un evento de la placa. Los sensores físicos adicionales necesitan firmware/adaptadores explícitos; conectar una placa no permite inferir qué dispositivos o pines contiene.

Para llevar tu propio control al banco, hacé que las funciones que leen sensores puedan tomar una observación del enlace, y que las funciones que escriben actuadores puedan transmitir la consigna al PC. Así se ejercita la misma lógica de decisión que usarás en el robot. Para probar un driver I²C, SPI, PWM o ADC sin modificarlo, además hace falta un dispositivo o una interfaz eléctrica que reproduzca esas señales en sus pines.

El integrador usa un paso de 5 ms y el enlace apunta a 25 intercambios/s; la interfaz visual tiene una cadencia independiente. El hilo físico tiene un plazo máximo de 250 ms para recibir una orden vigente antes de volver a la postura de reposo virtual. Un atasco del proceso anfitrión puede retrasar esa reacción. Se muestran retraso del ciclo, pasos de reloj omitidos, relación entre tiempo simulado y real y latencia del enlace. **Windows, USB y el navegador ofrecen tiempo real blando.** La cifra medida incluye el camino PC → placa → PC desde la emisión de la observación hasta la recepción del comando. Al cerrar la sesión se cierran el puerto y el contexto gráfico.

## Resultados de prueba en el PC

El 29 de noviembre de 2026 se completaron cuatro pruebas específicas del banco y dos del laboratorio. Se verificaron marcha y detención, imágenes de ambas cámaras, validación de tramas y vuelta a reposo al perder comandos mediante un enlace de prueba en memoria. En Edge se ejecutó el banco desde el Lab, se salió del Lab, se abrió otra sesión y se detuvo desde la interfaz. En una ejecución con las dos cámaras activas y el controlador por software, la distancia pasó de 0,973 a 0,326 m. A los 9,31 s simulados, el torso había avanzado 0,66 m, el LED indicaba detención y el cociente entre tiempo simulado y real fue 0,996. El rendimiento varía con la carga del equipo. El firmware ESP32 queda pendiente de compilación para la placa elegida y validación física, al igual que el controlador en Raspberry Pi, los sensores conectados y la latencia USB real.

## Repositorios evaluados

- [MuJoCo](https://github.com/google-deepmind/mujoco) proporciona dinámica articulada, contactos, sensores y cámaras. La integración usa sus bindings de Python 3.3.7 (Apache-2.0), con un modelo propio. El servidor importa el motor y abre el renderizador bajo demanda.
- [pySerial](https://github.com/pyserial/pyserial) implementa el transporte serie que usa el banco (3.5, BSD). El navegador consume el WebSocket local de SERAPH; el firmware continúa ejecutándose en la placa.
- [Webots](https://github.com/cyberbotics/webots) ofrece un entorno completo con editor, robots, sensores y controladores. Es una opción si se desea diseñar el mundo del robot en una aplicación dedicada.
- [Gazebo y ros2_control](https://github.com/ros-controls/gz_ros2_control) ofrecen una ruta de integración futura si los controladores reales adoptan ROS 2. La primera entrega usa USB serie para que una placa pequeña pueda cerrar el bucle directamente.

Los paquetes instalados conservan sus avisos de licencia. La escena MJCF, la consola de SERAPH y los ejemplos del protocolo son originales. La validación con un ESP32, Raspberry Pi, motores y sensores concretos requiere esos dispositivos y sus parámetros.
