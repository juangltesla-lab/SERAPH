// SERAPH-HIL/1. ESP32 con Arduino Core y ArduinoJson 7.
// El firmware controla solo la planta virtual. No configura salidas de motor.
#include <Arduino.h>
#include <ArduinoJson.h>
#include <math.h>

static char line[768];
static size_t length = 0;
static bool overflow = false;
static bool stopped = false;
static bool obstacle = false;
static unsigned long lastSense = 0;
static unsigned long lastHello = 0;

void setup() {
  Serial.begin(115200);
#ifdef HIL_DIGITAL_INPUT
  pinMode(HIL_DIGITAL_INPUT, INPUT_PULLUP);
#endif
}

void control() {
  JsonDocument sense;
  if (deserializeJson(sense, line) || sense["v"] != 1 || sense["type"] != "sense") return;
  lastSense = millis();
  const float t = sense["t_s"];
  const bool wasStopped = stopped;
  obstacle = !sense["range_m"].isNull() && sense["range_m"].as<float>() <= (obstacle ? .45f : .35f);
  bool physicalHold = false;
#ifdef HIL_DIGITAL_INPUT
  const int digitalState = digitalRead(HIL_DIGITAL_INPUT);
  physicalHold = digitalState == LOW;
#endif
  stopped = obstacle || physicalHold;
  JsonDocument reply;
  reply["v"] = 1;
  reply["type"] = "cmd";
  reply["ack"] = sense["seq"].as<unsigned long>();
  JsonArray joints = reply["deg"].to<JsonArray>();
  const float phases[] = {0, .5f, .75f, .25f};
  for (float offset : phases) {
    const float p = fmodf(t * 1.25f + offset, 1.f);
    const float swing = (p - .72f) / .28f;
    const float x = .034f * (p < .72f ? 1.f - 2.f * p / .72f : 2.f * swing - 1.f);
    const float depth = p < .72f ? .185f : .185f - .038f * sinf(PI * swing);
    const float knee = 2.f * acosf(hypotf(x, depth) / .21f);
    joints.add(stopped ? -25.f : degrees(-atan2f(x, depth) - knee / 2.f));
    joints.add(stopped ? 50.f : degrees(knee));
  }
  const float lateral = sense["mic_rel"][0].as<float>() - sense["mic_rel"][1].as<float>();
  joints.add(constrain(240.f * lateral, -30.f, 30.f));
  reply["led"] = stopped;
  if (stopped && !wasStopped) {
    reply["say"] = physicalHold ? "Pausa desde el banco fisico." : "Obstaculo delante. Detengo la marcha.";
  }
#ifdef HIL_DIGITAL_INPUT
  reply["measured"]["digital_in"] = digitalState;
#endif
  serializeJson(reply, Serial);
  Serial.write('\n');
}

void loop() {
  const unsigned long now = millis();
  if ((lastSense == 0 || now - lastSense > 500) && now - lastHello >= 400) {
    Serial.println("{\"type\":\"hello\",\"v\":1}");
    lastHello = now;
  }
  while (Serial.available()) {
    const char c = Serial.read();
    if (c == '\n') {
      line[length] = '\0';
      if (!overflow) control();
      length = 0;
      overflow = false;
    } else if (length + 1 < sizeof(line)) {
      line[length++] = c;
    } else {
      overflow = true;
    }
  }
}
