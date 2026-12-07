/**
 * SERAPH 3D Ophanim Engine — Escena WebGL única y persistente.
 *
 * - Ojo central en (0, 0, 0) siempre visible (los anillos nunca lo ocluyen permanentemente).
 * - 9 anillos concéntricos en capas esféricas estrictamente disjuntas (cero intersecciones),
 *   orientación y precesión mediante cuaterniones con integración basada en delta-time (dt).
 * - Progresión secuencial de encendido para la pantalla de arranque (`setBootProgress`).
 * - Perfiles gráficos: embedded (RPi5, 30 FPS), balanced, desktop y auto (adaptativo).
 * - Reduce primero partículas, halos y DPR antes de sacrificar los 9 anillos o la fluidez.
 */
import { bandTile, globeTile, cloudBackdrop } from "./materials.js";

const TAU = Math.PI * 2;

export const RING_LABELS = [
  "1·Percepción",
  "2·Memoria",
  "3·Lenguaje",
  "4·Lógica",
  "5·Matemática",
  "6·Ciencia",
  "7·Pedagogía",
  "8·Personalidad",
  "9·Integración",
];

// 9 capas esféricas estrictamente disjuntas alrededor de (0, 0, 0) (ojo = 0.56).
// Los ángulos iniciales enmarcan el ojo central con apertura frontal clara.
const RING_SPECS = [
  { id: 1, name: "percepcion",   r: 0.86, t: 0.020, w: 0.056, tiles: 12, speed:  0.46, precSpeed:  0.14, axis: [ 0.22,  0.95,  0.22], prec: [ 0.78,  0.18,  0.60], init: [0.30, 0.22, 0.14], tint: [0.38, 0.94, 0.90] },
  { id: 2, name: "memoria",      r: 1.05, t: 0.021, w: 0.060, tiles: 14, speed: -0.39, precSpeed:  0.11, axis: [-0.40,  0.30,  0.86], prec: [ 0.22,  0.94, -0.24], init: [0.78, 0.35, 0.70], tint: [0.56, 0.82, 1.00] },
  { id: 3, name: "lenguaje",     r: 1.24, t: 0.022, w: 0.064, tiles: 16, speed:  0.34, precSpeed: -0.12, axis: [ 0.80, -0.34,  0.48], prec: [-0.30,  0.42,  0.86], init: [0.55, 0.95, 0.32], tint: [0.98, 0.78, 0.45] },
  { id: 4, name: "logica",       r: 1.44, t: 0.023, w: 0.068, tiles: 18, speed: -0.31, precSpeed:  0.10, axis: [ 0.18, -0.76, -0.62], prec: [ 0.92,  0.25, -0.29], init: [1.05, 0.28, 1.02], tint: [0.46, 0.92, 0.78] },
  { id: 5, name: "matematica",   r: 1.65, t: 0.024, w: 0.072, tiles: 20, speed:  0.28, precSpeed: -0.09, axis: [-0.70, -0.44,  0.56], prec: [ 0.14, -0.88,  0.45], init: [0.46, 1.22, 0.86], tint: [1.00, 0.70, 0.38] },
  { id: 6, name: "ciencia",      r: 1.87, t: 0.025, w: 0.076, tiles: 22, speed: -0.25, precSpeed:  0.08, axis: [ 0.56,  0.66, -0.50], prec: [-0.66,  0.54,  0.52], init: [0.92, 0.80, 1.44], tint: [0.42, 0.88, 1.00] },
  { id: 7, name: "pedagogia",    r: 2.10, t: 0.026, w: 0.080, tiles: 24, speed:  0.22, precSpeed: -0.08, axis: [-0.30,  0.84, -0.45], prec: [ 0.76, -0.28,  0.58], init: [0.70, 0.18, 1.98], tint: [0.94, 0.84, 0.52] },
  { id: 8, name: "personalidad", r: 2.34, t: 0.027, w: 0.084, tiles: 26, speed: -0.19, precSpeed:  0.07, axis: [ 0.88,  0.12,  0.46], prec: [-0.22,  0.90,  0.37], init: [1.18, 0.58, 0.42], tint: [1.00, 0.58, 0.42] },
  { id: 9, name: "integracion",  r: 2.59, t: 0.028, w: 0.088, tiles: 28, speed:  0.17, precSpeed: -0.06, axis: [ 0.14,  0.48,  0.86], prec: [ 0.85, -0.45,  0.27], init: [0.26, 1.02, 1.28], tint: [0.58, 0.96, 0.86] },
];

const GRAPHICS_PROFILES = {
  embedded: { name: "embedded", dprCap: 1.0,  cadenceMs: 33, segU: 60,  segV: 10, eyeU: 40, eyeV: 26, haloWidths: [0.028],              nodesPerRing: 8,  ambientStars: 24 },
  rpi5:     { name: "embedded", dprCap: 1.0,  cadenceMs: 33, segU: 60,  segV: 10, eyeU: 40, eyeV: 26, haloWidths: [0.028],              nodesPerRing: 8,  ambientStars: 24 },
  eco:      { name: "embedded", dprCap: 1.0,  cadenceMs: 33, segU: 60,  segV: 10, eyeU: 40, eyeV: 26, haloWidths: [0.028],              nodesPerRing: 8,  ambientStars: 24 },
  balanced: { name: "balanced", dprCap: 1.35, cadenceMs: 22, segU: 84,  segV: 12, eyeU: 52, eyeV: 32, haloWidths: [0.026, 0.062],       nodesPerRing: 12, ambientStars: 52 },
  desktop:  { name: "desktop",  dprCap: 1.75, cadenceMs: 16, segU: 112, segV: 14, eyeU: 64, eyeV: 40, haloWidths: [0.025, 0.058, 0.10], nodesPerRing: 16, ambientStars: 88 },
  high:     { name: "desktop",  dprCap: 1.75, cadenceMs: 16, segU: 112, segV: 14, eyeU: 64, eyeV: 40, haloWidths: [0.025, 0.058, 0.10], nodesPerRing: 16, ambientStars: 88 },
};

function vecNorm([x, y, z]) {
  const m = Math.hypot(x, y, z) || 1;
  return [x / m, y / m, z / m];
}
function qFromAxisAngle(axis, angle) {
  const [ax, ay, az] = vecNorm(axis);
  const half = angle * 0.5;
  const s = Math.sin(half);
  return [Math.cos(half), ax * s, ay * s, az * s];
}
function qMul(a, b) {
  return [
    a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
    a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
    a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
    a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
  ];
}
function qNormalize(q) {
  const m = Math.hypot(q[0], q[1], q[2], q[3]) || 1;
  return [q[0] / m, q[1] / m, q[2] / m, q[3] / m];
}
function qToMat3([w, x, y, z]) {
  const xx = x * x, yy = y * y, zz = z * z;
  const xy = x * y, xz = x * z, yz = y * z;
  const wx = w * x, wy = w * y, wz = w * z;
  return new Float32Array([
    1 - 2 * (yy + zz), 2 * (xy + wz),     2 * (xz - wy),
    2 * (xy - wz),     1 - 2 * (xx + zz), 2 * (yz + wx),
    2 * (xz + wy),     2 * (yz - wx),     1 - 2 * (xx + yy),
  ]);
}

const surfaceVS = `
attribute vec3 pos;
attribute vec3 normal;
attribute vec2 uv;
uniform mat3 rotation;
uniform mat3 eyeGaze;
uniform vec2 projection;
uniform float shell;
uniform float scale;
varying vec3 n;
varying vec3 world;
varying vec2 tex;
varying vec3 vLocalEye;
varying vec3 vHeadDir;
void main() {
  n = normalize(rotation * normal);
  world = (rotation * (pos * scale)) + n * shell;
  tex = uv;
  vLocalEye = normalize(pos);
  vHeadDir = normalize(eyeGaze * pos);
  float w = 13.4 - world.z;
  gl_Position = vec4(world.xy * projection, 1.055 * w - 1.0275, w);
}`;

const surfaceFS = `
precision mediump float;
varying vec3 n;
varying vec3 world;
varying vec2 tex;
varying vec3 vLocalEye;
varying vec3 vHeadDir;
uniform sampler2D pattern;
uniform float eye;
uniform float halo;
uniform float time;
uniform float speaking;
uniform float energy;
uniform float alarm;
uniform float ringActivity;
uniform float opacity;
uniform vec3 accent;
uniform float colorBlend;
uniform float pupilScale;
uniform float lidUpper;
uniform float lidLower;
uniform float lidTilt;
void main() {
  vec3 N = normalize(n);
  vec3 V = normalize(vec3(0.0, 0.0, 13.4) - world);
  vec3 L = normalize(vec3(-0.42, 0.68, 0.66));
  vec3 R = reflect(-V, N);
  float diffuse = max(0.0, dot(N, L));
  float rim = pow(1.0 - max(0.0, dot(N, V)), 2.8);
  float line = pow(max(0.0, 1.0 - abs(fract(tex.y) - 0.035) * 14.0), 2.0);
  float pulse = pow(0.5 + 0.5 * cos(tex.x * 1.15 - time * (2.2 + ringActivity * 2.5)), 8.0) * (energy + ringActivity * 0.75);
  vec3 emission = mix(accent, vec3(1.0, 0.28, 0.16), alarm);

  if (halo > 0.0) {
    float alpha = halo * opacity * (0.36 + ringActivity * 0.65 + pulse * 0.55);
    gl_FragColor = vec4(emission, alpha);
    return;
  }

  vec3 base = texture2D(pattern, tex).rgb;
  if (colorBlend > 0.01) {
    float lum = dot(base, vec3(0.299, 0.587, 0.114));
    base = mix(base, vec3(lum) * accent * 1.45, colorBlend);
  }
  float softBox = pow(max(0.0, dot(R, normalize(vec3(-0.52, 0.70, 0.54)))), eye > 0.5 ? 54.0 : 18.0);
  float coldBox = pow(max(0.0, dot(R, normalize(vec3(0.80, -0.22, 0.52)))), 24.0);
  vec3 color = base * (0.50 + 0.58 * diffuse) + vec3(0.98, 0.87, 0.72) * softBox * 0.62 + vec3(0.56, 0.84, 1.0) * coldBox * 0.28;

  if (eye > 0.5) {
    // Reconstrucción procedimental del ojo central: pupila dinámica, iris, reflejos corneales y párpados 3D
    vec3 le = normalize(vLocalEye);
    float radAng = acos(clamp(le.z, -1.0, 1.0));
    float q = radAng / 0.94;
    float pEdge = clamp(pupilScale, 0.18, 0.52);

    if (q < 0.98) {
      float ang = atan(le.y, le.x);
      float fibers = 0.5 + 0.5 * sin(ang * 36.0 + q * 10.0) * cos(ang * 17.0 - q * 5.0);
      vec3 irisCol = mix(vec3(0.06, 0.36, 0.56), emission * 1.15, 0.55 + 0.30 * fibers);
      float techRing = exp(-140.0 * pow(q - mix(0.56, 0.74, pEdge), 2.0));
      irisCol += vec3(0.95, 0.82, 0.54) * techRing * (0.45 + energy * 0.35);
      // Mezclar textura base con iris procedimental para máxima riqueza y nitidez
      color = mix(color, irisCol * (0.52 + 0.58 * diffuse), 0.42);
      // Pupila con dilatación/contracción real suave
      float pupilMask = 1.0 - smoothstep(pEdge - 0.035, pEdge + 0.025, q);
      vec3 pupilCol = vec3(0.015, 0.035, 0.055) + emission * (0.04 + speaking * 0.08);
      color = mix(color, pupilCol, pupilMask);
      // Halo fino alrededor del borde pupilar
      float pupRim = exp(-180.0 * pow(q - (pEdge + 0.03), 2.0));
      color += emission * pupRim * (0.28 + speaking * 0.35);
    }

    // Reflejos especulares corneales (primario + secundario)
    float high = pow(max(0.0, dot(R, normalize(vec3(-0.30, 0.44, 0.84)))), 120.0);
    float glint2 = pow(max(0.0, dot(R, normalize(vec3(0.38, -0.26, 0.88)))), 84.0) * 0.42;
    color += vec3(0.96, 1.0, 1.0) * (high + glint2) + 0.25 * rim * mix(vec3(0.84, 0.88, 0.90), emission, 0.45);
    color += (speaking * 0.36 + energy * 0.12) * mix(vec3(0.24, 0.74, 1.0), emission, 0.35) * (0.35 + rim);

    // Párpados superior e inferior en espacio de cabeza (independientes de la rotación ocular)
    vec3 hd = normalize(vHeadDir);
    float xCurve = 0.18 * hd.x * hd.x;
    float upperEdge = mix(0.96, -0.02, clamp(lidUpper, 0.0, 1.0)) - xCurve + lidTilt * hd.x;
    float lowerEdge = mix(-0.96, 0.02, clamp(lidLower, 0.0, 1.0)) + xCurve - lidTilt * 0.35 * hd.x;
    float dUpper = upperEdge - hd.y;
    float dLower = hd.y - lowerEdge;
    float minClear = min(dUpper, dLower);

    // Sombra suave proyectada por el párpado sobre el globo ocular
    float lidShadow = mix(0.55, 1.0, smoothstep(0.0, 0.14, minClear));
    color *= lidShadow;

    // Máscara suave de párpado (estética celestial azul-obsidiana con filo dorado)
    float isLid = 1.0 - smoothstep(-0.015, 0.018, minClear);
    if (isLid > 0.01 && hd.z > -0.25) {
      vec3 lidBase = vec3(0.055, 0.105, 0.145) * (0.55 + 0.65 * diffuse);
      float goldRim = exp(-120.0 * minClear * minClear) * (0.75 + 0.25 * energy);
      vec3 lidColor = lidBase + vec3(0.92, 0.76, 0.46) * (goldRim * 0.85 + rim * 0.28);
      color = mix(color, lidColor, isLid);
    }
  } else {
    vec2 cell = fract(tex);
    float branch = abs(cell.y - (0.11 + 0.14 * abs(cell.x * 2.0 - 1.0)));
    float trace = exp(-140.0 * min(branch, abs(1.0 - cell.y - (0.11 + 0.14 * abs(cell.x * 2.0 - 1.0)))));
    float lightNode = exp(-48.0 * distance(vec2(cell.x * 1.75, cell.y), vec2(0.875, 0.11)));
    color += vec3(0.98, 0.85, 0.65) * rim * (0.30 + ringActivity * 0.25);
    color += emission * (line * 0.52 + trace * 0.48 + lightNode * 0.95) * (0.42 + ringActivity * 0.85 + pulse * 1.35);
  }
  gl_FragColor = vec4(color * opacity, opacity);
}`;

const pointVS = `
attribute vec3 pos;
attribute float phaseOffset;
uniform mat3 rotation;
uniform vec2 projection;
uniform float pointSize;
uniform float time;
uniform float activity;
varying float glow;
void main() {
  vec3 world = rotation * pos;
  float w = 13.4 - world.z;
  gl_Position = vec4(world.xy * projection, 1.055 * w - 1.0275, w);
  float wave = 0.5 + 0.5 * sin(time * (3.0 + activity * 3.0) + phaseOffset);
  glow = 0.45 + 0.55 * wave;
  gl_PointSize = pointSize * (10.5 / max(3.5, w)) * (0.78 + 0.45 * activity + 0.22 * wave);
}`;

const pointFS = `
precision mediump float;
uniform vec3 accent;
uniform float alphaScale;
varying float glow;
void main() {
  vec2 d = gl_PointCoord - vec2(0.5);
  float r2 = dot(d, d);
  if (r2 > 0.25) discard;
  float core = exp(-r2 * 22.0);
  float halo = exp(-r2 * 7.0) * 0.55;
  vec3 col = mix(accent, vec3(1.0, 0.98, 0.90), core);
  gl_FragColor = vec4(col, (core + halo) * glow * alphaScale);
}`;

function compile(gl, type, source) {
  const shader = gl.createShader(type);
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(shader));
  return shader;
}

function linkProgram(gl, vs, fs) {
  const p = gl.createProgram();
  for (const [type, src] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]]) {
    const sh = compile(gl, type, src);
    gl.attachShader(p, sh);
    gl.deleteShader(sh);
  }
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(p));
  return p;
}

function makeBuffer(gl, target, array) {
  const b = gl.createBuffer();
  gl.bindBuffer(target, b);
  gl.bufferData(target, array, gl.STATIC_DRAW);
  return b;
}

function buildMesh(gl, columns, rows, vertexAt) {
  const v = [], indices = [];
  for (let j = 0; j <= rows; j++) for (let i = 0; i <= columns; i++) v.push(...vertexAt(i / columns, j / rows));
  for (let j = 0; j < rows; j++) for (let i = 0; i < columns; i++) {
    const a = j * (columns + 1) + i, b = a + columns + 1;
    indices.push(a, a + 1, b, a + 1, b + 1, b);
  }
  return {
    v: makeBuffer(gl, gl.ARRAY_BUFFER, new Float32Array(v)),
    i: makeBuffer(gl, gl.ELEMENT_ARRAY_BUFFER, new Uint16Array(indices)),
    len: indices.length,
  };
}

function buildSphere(gl, uSeg, vSeg) {
  return buildMesh(gl, uSeg, vSeg, (u, v) => {
    const lat = v * Math.PI, lon = u * TAU;
    const x = Math.sin(lat) * Math.cos(lon), y = Math.cos(lat), z = Math.sin(lat) * Math.sin(lon);
    return [x * 0.56, y * 0.56, z * 0.56, x, y, z, u, v];
  });
}

function buildTorus(gl, r, t, w, tiles, uSeg, vSeg) {
  return buildMesh(gl, uSeg, vSeg, (u, v) => {
    const a = u * TAU, b = v * TAU;
    const ca = Math.cos(a), sa = Math.sin(a), cb = Math.cos(b), sb = Math.sin(b);
    const radial = r + t * cb;
    const norm = Math.hypot(cb / t, sb / w);
    return [ca * radial, sa * radial, w * sb, (ca * cb) / (t * norm), (sa * cb) / (t * norm), sb / (w * norm), u * tiles, 2 * v + 0.5];
  });
}

function buildRingNodes(gl, r, w, count) {
  const data = [];
  for (let i = 0; i < count; i++) {
    const a = (i / count) * TAU;
    const zOff = (i % 2 === 0 ? 1 : -1) * w * 0.65;
    data.push(Math.cos(a) * (r + 0.02), Math.sin(a) * (r + 0.02), zOff, i * 0.9);
  }
  return { v: makeBuffer(gl, gl.ARRAY_BUFFER, new Float32Array(data)), count };
}

function buildAmbientField(gl, count) {
  const data = [];
  for (let i = 0; i < count; i++) {
    const phi = Math.acos(1 - 2 * ((i + 0.5) / count));
    const theta = TAU * ((i * 1.6180339) % 1);
    const rad = 2.82 + (i % 7) * 0.14;
    data.push(rad * Math.sin(phi) * Math.cos(theta), rad * Math.cos(phi), rad * Math.sin(phi) * Math.sin(theta), i * 0.65);
  }
  return { v: makeBuffer(gl, gl.ARRAY_BUFFER, new Float32Array(data)), count };
}

function uploadTexture(gl, image) {
  const tex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, image);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.generateMipmap(gl.TEXTURE_2D);
  return tex;
}

const STATE_SPEEDS = {
  reposo: 0.44, listo: 0.44, escucha: 0.74, escuchando: 0.74,
  recuperacion_memoria: 0.86, procesamiento: 1.06, procesando: 1.06,
  validacion_matematica: 1.28, generacion: 0.96, hablando: 0.84,
  curiosidad: 0.82, sorpresa: 1.32, humor: 0.94, high_five: 1.48, interrumpido: 0.52,
  error: 0.28,
};
const STATE_ENERGY = {
  reposo: 0.36, listo: 0.36, escucha: 0.64, escuchando: 0.64,
  recuperacion_memoria: 0.72, procesamiento: 0.82, procesando: 0.82,
  validacion_matematica: 0.96, generacion: 0.86, hablando: 0.78,
  curiosidad: 0.74, sorpresa: 0.94, humor: 0.84, high_five: 1.08, interrumpido: 0.72,
  error: 0.48,
};

function defaultProfileForDevice(requested) {
  if (requested && requested !== "auto" && GRAPHICS_PROFILES[requested]) return GRAPHICS_PROFILES[requested];
  const smallEmbedded = Math.min(window.innerWidth, window.innerHeight) <= 640 || (navigator.hardwareConcurrency && navigator.hardwareConcurrency <= 4);
  return smallEmbedded ? GRAPHICS_PROFILES.embedded : GRAPHICS_PROFILES.balanced;
}

// Expresiones paramétricas compuestas (Sección 27 — interpoladas continuamente, nunca animaciones rígidas)
const EXPRESSION_PRESETS = {
  reposo:        { lidUpper: 0.14, lidLower: 0.08, lidTilt:  0.00, pupil: 0.34, tiltZ:  0.00, tiltX:  0.00, ringEnergy: 0.36, speedBoost: 1.00, breath: 0.012, blinkScale: 1.00 },
  escucha:       { lidUpper: 0.06, lidLower: 0.04, lidTilt:  0.00, pupil: 0.41, tiltZ:  0.06, tiltX: -0.04, ringEnergy: 0.64, speedBoost: 1.15, breath: 0.018, blinkScale: 0.85 },
  procesando:    { lidUpper: 0.24, lidLower: 0.16, lidTilt:  0.04, pupil: 0.28, tiltZ: -0.05, tiltX:  0.05, ringEnergy: 0.84, speedBoost: 1.35, breath: 0.022, blinkScale: 0.72 },
  hablando:      { lidUpper: 0.10, lidLower: 0.08, lidTilt:  0.00, pupil: 0.37, tiltZ:  0.03, tiltX: -0.02, ringEnergy: 0.78, speedBoost: 1.18, breath: 0.020, blinkScale: 1.05 },
  curiosidad:    { lidUpper: 0.03, lidLower: 0.04, lidTilt:  0.08, pupil: 0.44, tiltZ:  0.14, tiltX: -0.05, ringEnergy: 0.74, speedBoost: 1.22, breath: 0.024, blinkScale: 0.90 },
  concentracion: { lidUpper: 0.28, lidLower: 0.22, lidTilt:  0.00, pupil: 0.25, tiltZ: -0.03, tiltX:  0.03, ringEnergy: 0.90, speedBoost: 1.30, breath: 0.014, blinkScale: 0.65 },
  entusiasmo:    { lidUpper: 0.02, lidLower: 0.12, lidTilt:  0.00, pupil: 0.46, tiltZ:  0.07, tiltX: -0.08, ringEnergy: 1.05, speedBoost: 1.55, breath: 0.032, blinkScale: 1.20 },
  escepticismo:  { lidUpper: 0.36, lidLower: 0.26, lidTilt:  0.18, pupil: 0.27, tiltZ: -0.11, tiltX:  0.04, ringEnergy: 0.56, speedBoost: 0.88, breath: 0.010, blinkScale: 0.75 },
  humor:         { lidUpper: 0.16, lidLower: 0.28, lidTilt: -0.06, pupil: 0.40, tiltZ:  0.10, tiltX: -0.03, ringEnergy: 0.82, speedBoost: 1.26, breath: 0.026, blinkScale: 1.15 },
  sorpresa:      { lidUpper: 0.00, lidLower: 0.00, lidTilt:  0.00, pupil: 0.49, tiltZ:  0.04, tiltX: -0.12, ringEnergy: 1.08, speedBoost: 1.62, breath: 0.034, blinkScale: 0.60 },
  high_five:     { lidUpper: 0.02, lidLower: 0.22, lidTilt: -0.03, pupil: 0.47, tiltZ:  0.11, tiltX: -0.09, ringEnergy: 1.18, speedBoost: 1.72, breath: 0.038, blinkScale: 1.35 },
  interrumpido:  { lidUpper: 0.08, lidLower: 0.06, lidTilt:  0.06, pupil: 0.43, tiltZ: -0.09, tiltX: -0.06, ringEnergy: 0.76, speedBoost: 0.62, breath: 0.015, blinkScale: 1.60 },
};

const GAZE_TARGETS = {
  front:          [ 0.00,  0.00],
  card:           [ 0.26, -0.04],
  equation:       [ 0.30, -0.09],
  lab:            [-0.22, -0.10],
  camera:         [ 0.00,  0.16],
  think_up_left:  [-0.24,  0.18],
  think_up_right: [ 0.24,  0.18],
  down_subtle:    [ 0.00, -0.16],
};

export function mountOphanim(canvas, readVisualState, readMeter, options = {}) {
  const settings = { alpha: true, antialias: true, depth: true, powerPreference: "low-power" };
  const gl = canvas.getContext("webgl", settings);
  const fallback = () => {
    canvas.hidden = true;
    const msg = document.getElementById("renderer-status");
    if (msg) {
      msg.hidden = false;
      msg.textContent = "El navegador no pudo iniciar el escenario 3D con WebGL.";
    }
  };
  if (!gl) { fallback(); return null; }

  const band = bandTile();
  const globe = globeTile();
  const host = canvas.parentElement;
  if (host) host.style.backgroundImage = "url(" + cloudBackdrop() + ")";

  let requestedProfile = options.profile || "auto";
  let activeProfile = defaultProfileForDevice(requestedProfile);
  let ringCount = Math.max(3, Math.min(9, Number(options.ringCount) || 9));
  let speedMultiplier = Math.max(0.15, Math.min(2.8, Number(options.speedMultiplier) || 1.0));
  let intensityMultiplier = Math.max(0.2, Math.min(2.2, Number(options.intensityMultiplier) || 1.0));
  let scaleMultiplier = 1.0;
  let particleDensity = 1.0;
  let expressiveIntensity = 1.0;
  let blinkRate = 1.0;
  let dynamism = 1.0;
  let ringColorOverride = null; // [r, g, b] en 0..1 o null para tintes originales
  let eyeColorOverride = null;  // [r, g, b] en 0..1 o null para celeste original
  let backgroundTheme = "celestial";

  // Estado del motor de expresividad procedimental (ojo + párpados + pupila + inclinación global + anillos)
  let activeExpression = { intent: "reposo", intensity: 0.7, gazeTarget: "front", expiresAt: 0 };
  let curPupil = 0.34, curLidUpper = 0.14, curLidLower = 0.08, curLidTilt = 0.0;
  let curGazeYaw = 0.0, curGazePitch = 0.0;
  let saccadeYaw = 0.0, saccadePitch = 0.0, nextSaccadeAt = 1.4;
  let curTiltZ = 0.0, curTiltX = 0.0, curBreath = 0.012;
  let blinkPhase = 0.0, blinkTimer = 0.0, blinkActive = false, blinkDuration = 0.22, blinkKind = "full";
  let nextBlinkIn = 2.8, pendingDoubleBlink = false, blinkCount = 0, simClock = 0.0;

  const COLOR_MAP = {
    default: null, original: null, predeterminado: null,
    rojo: [1.0, 0.24, 0.20], red: [1.0, 0.24, 0.20],
    azul: [0.24, 0.62, 1.0], blue: [0.24, 0.62, 1.0],
    verde: [0.22, 0.92, 0.56], green: [0.22, 0.92, 0.56],
    dorado: [0.98, 0.80, 0.36], oro: [0.98, 0.80, 0.36], gold: [0.98, 0.80, 0.36],
    violeta: [0.74, 0.36, 1.0], morado: [0.68, 0.30, 0.98], purpura: [0.72, 0.26, 0.94], violet: [0.74, 0.36, 1.0],
    cian: [0.26, 0.95, 0.92], turquesa: [0.30, 0.92, 0.84], cyan: [0.26, 0.95, 0.92],
    blanco: [0.96, 0.98, 1.0], white: [0.96, 0.98, 1.0],
    naranja: [1.0, 0.55, 0.22], orange: [1.0, 0.55, 0.22],
    rosa: [1.0, 0.42, 0.72], magenta: [0.98, 0.28, 0.76], amarillo: [1.0, 0.90, 0.32],
  };

  function parseColorRgb(raw) {
    if (!raw) return null;
    const key = String(raw).trim().toLowerCase();
    if (key in COLOR_MAP) return COLOR_MAP[key];
    const m = key.match(/^#([0-9a-f]{6})$/);
    if (m) {
      const hex = m[1];
      return [
        parseInt(hex.slice(0, 2), 16) / 255,
        parseInt(hex.slice(2, 4), 16) / 255,
        parseInt(hex.slice(4, 6), 16) / 255,
      ];
    }
    return null;
  }
  let bootProgress = 1.0; // 0..1 durante pantalla de arranque (ojo -> anillos secuenciales)

  let surfProg, surfAttr, surfUni;
  let ptProg, ptAttr, ptUni;
  let metalTex, irisTex, eyeMesh, ambientField;
  let ringObjects = [];
  let projX = 1, projY = 1, curDpr = 1;
  let geometryBuildCount = 0;

  function disposeGeometry() {
    if (eyeMesh) { gl.deleteBuffer(eyeMesh.v); gl.deleteBuffer(eyeMesh.i); eyeMesh = null; }
    if (ambientField) { gl.deleteBuffer(ambientField.v); ambientField = null; }
    for (const r of ringObjects) {
      if (r.mesh) { gl.deleteBuffer(r.mesh.v); gl.deleteBuffer(r.mesh.i); }
      if (r.nodes) { gl.deleteBuffer(r.nodes.v); }
    }
    ringObjects = [];
  }

  function buildSceneGeometry() {
    disposeGeometry();
    geometryBuildCount++;
    eyeMesh = buildSphere(gl, activeProfile.eyeU, activeProfile.eyeV);
    ambientField = buildAmbientField(gl, activeProfile.ambientStars);
    ringObjects = RING_SPECS.map((spec) => {
      const qx = qFromAxisAngle([1, 0, 0], spec.init[0]);
      const qy = qFromAxisAngle([0, 1, 0], spec.init[1]);
      const qz = qFromAxisAngle([0, 0, 1], spec.init[2]);
      return {
        spec,
        mesh: buildTorus(gl, spec.r, spec.t, spec.w, spec.tiles, activeProfile.segU, activeProfile.segV),
        nodes: buildRingNodes(gl, spec.r, spec.w, activeProfile.nodesPerRing),
        q: qNormalize(qMul(qz, qMul(qy, qx))),
        activity: 0.25,
        rotMat: new Float32Array(9),
      };
    });
  }

  function initGL() {
    surfProg = linkProgram(gl, surfaceVS, surfaceFS);
    surfAttr = {}; surfUni = {};
    for (const k of ["pos", "normal", "uv"]) surfAttr[k] = gl.getAttribLocation(surfProg, k);
    for (const k of [
      "rotation", "eyeGaze", "projection", "shell", "scale", "eye", "time", "speaking",
      "energy", "alarm", "halo", "ringActivity", "opacity", "accent", "colorBlend",
      "pupilScale", "lidUpper", "lidLower", "lidTilt",
    ]) {
      surfUni[k] = gl.getUniformLocation(surfProg, k);
    }

    ptProg = linkProgram(gl, pointVS, pointFS);
    ptAttr = { pos: gl.getAttribLocation(ptProg, "pos"), phaseOffset: gl.getAttribLocation(ptProg, "phaseOffset") };
    ptUni = {};
    for (const k of ["rotation", "projection", "pointSize", "time", "activity", "accent", "alphaScale"]) {
      ptUni[k] = gl.getUniformLocation(ptProg, k);
    }

    metalTex = uploadTexture(gl, band);
    irisTex = uploadTexture(gl, globe);
    buildSceneGeometry();

    gl.clearColor(0, 0, 0, 0);
    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LEQUAL);
  }

  let failed = false;
  try { initGL(); } catch { fallback(); return null; }

  canvas.addEventListener("webglcontextlost", (ev) => { ev.preventDefault(); failed = true; fallback(); });
  canvas.addEventListener("webglcontextrestored", () => {
    try {
      initGL(); failed = false; canvas.hidden = false;
      const msg = document.getElementById("renderer-status");
      if (msg) msg.hidden = true;
      resize(); start();
    } catch { fallback(); }
  });

  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  let phase = 0, speed = 0.44, energy = 0.36, level = 0, alarm = 0;
  let last = 0, visible = true, scheduled = 0, slowStreak = 0;
  let eyeQ = [1, 0, 0, 0], ambientQ = [1, 0, 0, 0];
  let fpsAvg = 30, frameMsAvg = 4, framesRendered = 0, lastMetricsPost = 0;

  function resize() {
    const r = canvas.getBoundingClientRect();
    if (r.width < 2 || r.height < 2) return;
    curDpr = Math.min(devicePixelRatio || 1, activeProfile.dprCap);
    canvas.width = Math.max(1, Math.round(r.width * curDpr));
    canvas.height = Math.max(1, Math.round(r.height * curDpr));
    gl.viewport(0, 0, canvas.width, canvas.height);
    const aspect = canvas.width / canvas.height;
    const focal = 4.68 * Math.min(1, aspect);
    projX = focal / aspect;
    projY = focal;
  }

  function drawSurface(mesh, rot) {
    gl.bindBuffer(gl.ARRAY_BUFFER, mesh.v);
    gl.vertexAttribPointer(surfAttr.pos, 3, gl.FLOAT, false, 32, 0);
    gl.vertexAttribPointer(surfAttr.normal, 3, gl.FLOAT, false, 32, 12);
    gl.vertexAttribPointer(surfAttr.uv, 2, gl.FLOAT, false, 32, 24);
    gl.uniformMatrix3fv(surfUni.rotation, false, rot);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, mesh.i);
    gl.drawElements(gl.TRIANGLES, mesh.len, gl.UNSIGNED_SHORT, 0);
  }

  function drawPoints(buf, rot, accent, sizePx, activity, alphaScale) {
    gl.bindBuffer(gl.ARRAY_BUFFER, buf.v);
    gl.vertexAttribPointer(ptAttr.pos, 3, gl.FLOAT, false, 16, 0);
    gl.vertexAttribPointer(ptAttr.phaseOffset, 1, gl.FLOAT, false, 16, 12);
    gl.uniformMatrix3fv(ptUni.rotation, false, rot);
    gl.uniform3f(ptUni.accent, accent[0], accent[1], accent[2]);
    gl.uniform1f(ptUni.pointSize, sizePx * curDpr);
    gl.uniform1f(ptUni.activity, activity);
    gl.uniform1f(ptUni.alphaScale, alphaScale);
    gl.drawArrays(gl.POINTS, 0, buf.count);
  }

  function frame(now) {
    const dt = last > 0 ? Math.min((now - last) * 0.001, 0.05) : 0.016;
    const vis = readVisualState() || { state: "reposo", ring_weights: null };
    const state = vis.state || "reposo";
    const weights = Array.isArray(vis.ring_weights) && vis.ring_weights.length === 9 ? vis.ring_weights : null;
    const speaking = state === "hablando";

    const smooth = 1 - Math.exp(-dt * 6.0);
    speed += ((STATE_SPEEDS[state] ?? 0.44) - speed) * smooth;
    energy += ((STATE_ENERGY[state] ?? 0.36) - energy) * smooth;
    alarm += ((state === "error" ? 1 : 0) - alarm) * smooth;
    const meter = speaking ? Math.min(1, Math.max(0, Number(readMeter()) || 0)) : 0;
    level += (meter - level) * (1 - Math.exp(-dt * 18.0));

    const effDt = dt * (reduced.matches ? 0.3 : 1.0);
    simClock += dt;

    // 1. Resolver expresión paramétrica activa (transición suave hacia reposo si expiró)
    if (activeExpression.expiresAt > 0 && performance.now() > activeExpression.expiresAt) {
      activeExpression = { intent: "reposo", intensity: 0.5, gazeTarget: activeExpression.gazeTarget || "front", expiresAt: 0 };
    }
    const baseStateIntent = (state === "escuchando" || state === "escucha") ? "escucha"
      : (state === "procesando" || state === "procesamiento" || state === "validacion_matematica") ? "procesando"
      : (state === "hablando") ? "hablando"
      : "reposo";
    const chosenIntent = (activeExpression.intent && activeExpression.intent !== "reposo" && EXPRESSION_PRESETS[activeExpression.intent])
      ? activeExpression.intent
      : baseStateIntent;
    const preset = EXPRESSION_PRESETS[chosenIntent] || EXPRESSION_PRESETS.reposo;
    const exprGain = Math.max(0.0, expressiveIntensity * (activeExpression.intensity ?? 0.85));
    const dynGain = Math.max(0.2, dynamism);

    phase += effDt * (speed * (0.75 + 0.25 * preset.speedBoost * dynGain) + level * 0.65);

    // 2. Sistema de parpadeo natural (completo, parcial y doble parpadeo ocasional con intervalos no robóticos)
    if (!blinkActive) {
      nextBlinkIn -= dt * Math.max(0.2, blinkRate) * preset.blinkScale;
      if (nextBlinkIn <= 0) {
        blinkActive = true;
        blinkTimer = 0.0;
        blinkKind = Math.random() < 0.14 ? "partial" : "full";
        blinkDuration = blinkKind === "partial" ? 0.18 : 0.21;
        pendingDoubleBlink = !pendingDoubleBlink && blinkKind === "full" && Math.random() < 0.18;
        blinkCount++;
      }
    }
    if (blinkActive) {
      blinkTimer += dt;
      const u = blinkTimer / Math.max(0.08, blinkDuration);
      if (u >= 1.0) {
        blinkActive = false;
        blinkPhase = 0.0;
        if (pendingDoubleBlink) {
          pendingDoubleBlink = false;
          nextBlinkIn = 0.14 + Math.random() * 0.08;
        } else {
          nextBlinkIn = 2.3 + Math.random() * 3.4;
        }
      } else {
        // Cierre rápido (~35%) y apertura suave (~65%) como párpado orgánico
        const peak = blinkKind === "partial" ? 0.62 : 1.0;
        blinkPhase = u < 0.35 ? peak * Math.sin((u / 0.35) * (Math.PI * 0.5)) : peak * Math.cos(((u - 0.35) / 0.65) * (Math.PI * 0.5));
      }
    }

    // 3. Micro-sacadas y seguimiento suave hacia el objetivo contextual de mirada
    if (simClock >= nextSaccadeAt) {
      saccadeYaw = (Math.random() - 0.5) * 0.09 * Math.min(1.3, exprGain);
      saccadePitch = (Math.random() - 0.5) * 0.06 * Math.min(1.3, exprGain);
      nextSaccadeAt = simClock + 0.85 + Math.random() * 1.9;
    }
    const targetCoords = GAZE_TARGETS[activeExpression.gazeTarget] || GAZE_TARGETS.front;
    const idleDriftX = Math.sin(phase * 0.52) * (0.055 + level * 0.04) * dynGain;
    const idleDriftY = Math.cos(phase * 0.37) * (0.042 + level * 0.03) * dynGain;
    const wantYaw = Math.max(-0.42, Math.min(0.42, targetCoords[0] * Math.min(1.25, exprGain) + saccadeYaw + idleDriftX));
    const wantPitch = Math.max(-0.32, Math.min(0.32, targetCoords[1] * Math.min(1.25, exprGain) + saccadePitch + idleDriftY));
    const gazeSmooth = 1 - Math.exp(-dt * 9.5);
    curGazeYaw += (wantYaw - curGazeYaw) * gazeSmooth;
    curGazePitch += (wantPitch - curGazePitch) * gazeSmooth;

    // 4. Interpolación continua de pupila, párpados e inclinación global de la entidad
    const exprSmooth = 1 - Math.exp(-dt * 5.2);
    const wantPupil = Math.max(0.20, Math.min(0.49, preset.pupil + level * 0.055 * exprGain));
    const baseLidU = preset.lidUpper * (0.5 + 0.5 * Math.min(1.4, exprGain));
    const baseLidL = preset.lidLower * (0.5 + 0.5 * Math.min(1.4, exprGain));
    curPupil += (wantPupil - curPupil) * exprSmooth;
    curLidUpper += (baseLidU - curLidUpper) * exprSmooth;
    curLidLower += (baseLidL - curLidLower) * exprSmooth;
    curLidTilt += (preset.lidTilt * Math.min(1.4, exprGain) - curLidTilt) * exprSmooth;

    const effLidUpper = Math.min(1.0, curLidUpper + blinkPhase * (1.0 - curLidUpper));
    const effLidLower = Math.min(0.95, curLidLower + blinkPhase * 0.58 * (1.0 - curLidLower));

    // Inclinación y balanceo coherente de TODA la entidad (ojo + anillos alrededor de (0,0,0))
    const swayZ = Math.sin(phase * 0.42) * 0.028 * dynGain;
    const swayX = Math.cos(phase * 0.31) * 0.020 * dynGain;
    curTiltZ += ((preset.tiltZ * Math.min(1.4, exprGain) + swayZ) - curTiltZ) * exprSmooth;
    curTiltX += ((preset.tiltX * Math.min(1.4, exprGain) + swayX) - curTiltX) * exprSmooth;
    curBreath += (preset.breath * dynGain - curBreath) * exprSmooth;
    const breathFactor = 1.0 + Math.sin(phase * 1.45) * curBreath + level * 0.025;

    const entityQ = qNormalize(qMul(qFromAxisAngle([0, 0, 1], curTiltZ), qFromAxisAngle([1, 0, 0], curTiltX)));
    const gazeOnlyQ = qNormalize(qMul(qFromAxisAngle([0, 1, 0], curGazeYaw), qFromAxisAngle([1, 0, 0], curGazePitch)));
    const eyeGazeMat = qToMat3(gazeOnlyQ);
    eyeQ = qNormalize(qMul(entityQ, gazeOnlyQ));
    const eyeMat = qToMat3(eyeQ);

    ambientQ = qNormalize(qMul(qFromAxisAngle([0.15, 1, 0.08], effDt * 0.09), ambientQ));
    const ambientMat = qToMat3(qNormalize(qMul(entityQ, ambientQ)));

    const visibleRings = ringObjects.slice(0, ringCount);
    for (let idx = 0; idx < visibleRings.length; idx++) {
      const ring = visibleRings[idx];
      const targetAct = weights ? weights[idx] : (0.26 + (idx % 2 === 0 ? 0.08 : 0.02));
      ring.activity += (Math.min(1.2, targetAct * (0.7 + 0.35 * preset.ringEnergy) + level * 0.38) - ring.activity) * smooth;

      const spinDelta = effDt * speedMultiplier * dynGain * preset.speedBoost * ring.spec.speed * (0.72 + speed * 0.72 + ring.activity * 0.55 + level * 0.45);
      const precDelta = effDt * speedMultiplier * dynGain * ring.spec.precSpeed * (0.65 + speed * 0.45);
      const qSpin = qFromAxisAngle(ring.spec.axis, spinDelta);
      const qPrec = qFromAxisAngle(ring.spec.prec, precDelta);
      ring.q = qNormalize(qMul(qPrec, qMul(ring.q, qSpin)));
      // Componer orientación propia del anillo con la inclinación global compartida (centro común (0,0,0))
      ring.rotMat = qToMat3(qNormalize(qMul(entityQ, ring.q)));
    }

    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

    gl.useProgram(surfProg);
    gl.enableVertexAttribArray(surfAttr.pos);
    gl.enableVertexAttribArray(surfAttr.normal);
    gl.enableVertexAttribArray(surfAttr.uv);
    gl.uniform2f(surfUni.projection, projX, projY);
    gl.uniform1f(surfUni.speaking, level);
    gl.uniform1f(surfUni.alarm, alarm);
    gl.uniform1f(surfUni.time, phase);
    gl.uniform1f(surfUni.energy, (energy * (0.75 + 0.35 * preset.ringEnergy) + level * 0.85) * intensityMultiplier);
    gl.uniform1f(surfUni.shell, 0);
    gl.uniform1f(surfUni.halo, 0);
    gl.uniform1f(surfUni.pupilScale, curPupil);
    gl.uniform1f(surfUni.lidUpper, effLidUpper);
    gl.uniform1f(surfUni.lidLower, effLidLower);
    gl.uniform1f(surfUni.lidTilt, curLidTilt);
    gl.uniformMatrix3fv(surfUni.eyeGaze, false, eyeGazeMat);

    // Ojo central (aparece primero durante arranque)
    const eyeAlpha = Math.min(1, bootProgress / 0.25);
    if (eyeAlpha > 0.01) {
      gl.uniform1f(surfUni.eye, 1);
      gl.uniform1f(surfUni.scale, (0.72 + 0.28 * eyeAlpha) * scaleMultiplier);
      gl.uniform1f(surfUni.opacity, eyeAlpha);
      gl.uniform1f(surfUni.ringActivity, 0.5 + level * 0.5);
      const [er, eg, eb] = eyeColorOverride || [0.35, 0.84, 1.0];
      gl.uniform3f(surfUni.accent, er, eg, eb);
      gl.uniform1f(surfUni.colorBlend, eyeColorOverride ? 0.72 : 0.0);
      gl.bindTexture(gl.TEXTURE_2D, irisTex);
      drawSurface(eyeMesh, eyeMat);
    }

    // Anillos concéntricos (3 a 9, sin reconstruir geometrías al cambiar color/cantidad/velocidad)
    gl.uniform1f(surfUni.eye, 0);
    gl.uniform1f(surfUni.colorBlend, ringColorOverride ? 0.76 : 0.0);
    gl.bindTexture(gl.TEXTURE_2D, metalTex);
    for (let idx = 0; idx < visibleRings.length; idx++) {
      const ring = visibleRings[idx];
      const threshold = 0.22 + (idx / Math.max(1, visibleRings.length)) * 0.72;
      const ringAlpha = bootProgress >= 1 ? 1 : Math.max(0, Math.min(1, (bootProgress - threshold) / 0.14));
      if (ringAlpha <= 0.01) continue;
      const [ar, ag, ab] = ringColorOverride || ring.spec.tint;
      gl.uniform3f(surfUni.accent, ar, ag, ab);
      gl.uniform1f(surfUni.ringActivity, ring.activity);
      gl.uniform1f(surfUni.scale, (0.86 + 0.14 * ringAlpha) * scaleMultiplier * breathFactor);
      gl.uniform1f(surfUni.opacity, ringAlpha);
      drawSurface(ring.mesh, ring.rotMat);
    }

    // Halos aditivos ligeros
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE);
    gl.depthMask(false);
    gl.uniform1f(surfUni.scale, scaleMultiplier * breathFactor);
    for (const width of activeProfile.haloWidths) {
      gl.uniform1f(surfUni.shell, width);
      gl.uniform1f(surfUni.halo, width < 0.04 ? 0.072 : width < 0.08 ? 0.034 : 0.015);
      for (let idx = 0; idx < visibleRings.length; idx++) {
        const ring = visibleRings[idx];
        const threshold = 0.22 + (idx / Math.max(1, visibleRings.length)) * 0.72;
        const ringAlpha = bootProgress >= 1 ? 1 : Math.max(0, Math.min(1, (bootProgress - threshold) / 0.14));
        if (ringAlpha <= 0.01) continue;
        const [ar, ag, ab] = ringColorOverride || ring.spec.tint;
        gl.uniform3f(surfUni.accent, ar, ag, ab);
        gl.uniform1f(surfUni.ringActivity, ring.activity);
        gl.uniform1f(surfUni.opacity, ringAlpha);
        drawSurface(ring.mesh, ring.rotMat);
      }
    }

    // Nodos luminosos 3D y partículas orbitales
    gl.disableVertexAttribArray(surfAttr.normal);
    gl.disableVertexAttribArray(surfAttr.uv);
    gl.useProgram(ptProg);
    gl.enableVertexAttribArray(ptAttr.pos);
    gl.enableVertexAttribArray(ptAttr.phaseOffset);
    gl.uniform2f(ptUni.projection, projX, projY);
    gl.uniform1f(ptUni.time, phase);

    if (bootProgress > 0.4 && particleDensity > 0.02) {
      drawPoints(ambientField, ambientMat, ringColorOverride || [0.88, 0.78, 0.56], 3.2, energy * 0.6, 0.38 * bootProgress * particleDensity);
    }
    for (let idx = 0; idx < visibleRings.length; idx++) {
      const ring = visibleRings[idx];
      const threshold = 0.22 + (idx / Math.max(1, visibleRings.length)) * 0.72;
      const ringAlpha = bootProgress >= 1 ? 1 : Math.max(0, Math.min(1, (bootProgress - threshold) / 0.14));
      if (ringAlpha <= 0.01) continue;
      drawPoints(ring.nodes, ring.rotMat, ringColorOverride || ring.spec.tint, 5.0, ring.activity, 0.82 * ringAlpha * Math.max(0.25, particleDensity));
    }

    gl.disableVertexAttribArray(ptAttr.phaseOffset);
    gl.depthMask(true);
    gl.disable(gl.BLEND);
    framesRendered++;
  }

  function emitMetrics() {
    if (options.onMetrics) {
      options.onMetrics({
        fps: fpsAvg,
        frame_ms: frameMsAvg,
        profile: activeProfile.name,
        rings: ringCount,
        dpr: curDpr,
      });
    }
  }

  let manualSuspended = false;

  function tick(now) {
    scheduled = 0;
    if (failed || document.hidden || !visible || manualSuspended) return;
    const cadence = reduced.matches ? 55 : activeProfile.cadenceMs;
    if (now - last >= cadence - 2) {
      const before = performance.now();
      frame(now);
      const drawMs = performance.now() - before;
      if (last > 0) {
        const dtMs = Math.max(1, now - last);
        fpsAvg = fpsAvg * 0.88 + (1000 / dtMs) * 0.12;
      }
      frameMsAvg = frameMsAvg * 0.88 + drawMs * 0.12;
      if (requestedProfile === "auto" && activeProfile.name !== "embedded") {
        slowStreak = (drawMs > 14 || (last > 0 && now - last > cadence * 2.6)) ? slowStreak + 1 : Math.max(0, slowStreak - 0.35);
        if (slowStreak > 12) {
          activeProfile = GRAPHICS_PROFILES.embedded;
          buildSceneGeometry();
          resize();
          emitMetrics();
        }
      }
      if (options.onMetrics && now - lastMetricsPost > 6000) {
        lastMetricsPost = now;
        emitMetrics();
      }
      last = now;
    }
    scheduled = requestAnimationFrame(tick);
  }

  function start() {
    if (!scheduled && !failed && !document.hidden && visible && !manualSuspended) {
      scheduled = requestAnimationFrame(tick);
    }
  }

  new ResizeObserver(() => { if (!failed) resize(); start(); }).observe(canvas);
  new IntersectionObserver((entries) => { visible = entries[0].isIntersecting; start(); }).observe(canvas);
  document.addEventListener("visibilitychange", start);
  resize();
  start();

  const controller = {
    setBootProgress(p) {
      bootProgress = Math.max(0, Math.min(1, Number(p) || 0));
    },
    setRingCount(n) {
      const clamped = Math.max(3, Math.min(9, Number(n) || 9));
      if (clamped !== ringCount) {
        ringCount = clamped;
        emitMetrics();
      }
    },
    setRingColor(color) {
      ringColorOverride = parseColorRgb(color);
    },
    setEyeColor(color) {
      eyeColorOverride = parseColorRgb(color);
    },
    setBackground(theme) {
      backgroundTheme = String(theme || "celestial").toLowerCase();
      document.body.dataset.bgTheme = backgroundTheme;
    },
    setScale(sc) {
      scaleMultiplier = Math.max(0.65, Math.min(1.35, Number(sc) || 1.0));
    },
    setParticleDensity(d) {
      particleDensity = Math.max(0.0, Math.min(1.5, Number(d) ?? 1.0));
    },
    setProfile(name) {
      requestedProfile = name || "auto";
      const next = defaultProfileForDevice(requestedProfile);
      if (next.name !== activeProfile.name) {
        activeProfile = next;
        slowStreak = 0;
        buildSceneGeometry();
        resize();
      }
      emitMetrics();
    },
    setSpeedMultiplier(s) {
      speedMultiplier = Math.max(0.15, Math.min(2.8, Number(s) || 1.0));
    },
    setIntensityMultiplier(v) {
      intensityMultiplier = Math.max(0.2, Math.min(2.2, Number(v) || 1.0));
    },
    setExpressiveIntensity(v) {
      expressiveIntensity = Math.max(0.0, Math.min(1.8, Number(v) ?? 1.0));
    },
    setBlinkRate(v) {
      blinkRate = Math.max(0.2, Math.min(2.0, Number(v) || 1.0));
    },
    setDynamism(v) {
      dynamism = Math.max(0.2, Math.min(2.0, Number(v) || 1.0));
    },
    setExpression({ intent = "reposo", intensity = 0.85, gazeTarget, durationMs = 0 } = {}) {
      const cleanIntent = String(intent || "reposo").toLowerCase();
      activeExpression = {
        intent: cleanIntent in EXPRESSION_PRESETS ? cleanIntent : "reposo",
        intensity: Math.max(0.1, Math.min(1.6, Number(intensity) || 0.85)),
        gazeTarget: gazeTarget && gazeTarget in GAZE_TARGETS ? gazeTarget : (activeExpression.gazeTarget || "front"),
        expiresAt: durationMs > 0 ? performance.now() + durationMs : 0,
      };
    },
    setGazeTarget(target) {
      if (target && target in GAZE_TARGETS) {
        activeExpression = { ...activeExpression, gazeTarget: target };
      }
    },
    triggerBlink(kind = "full") {
      blinkActive = true;
      blinkTimer = 0.0;
      blinkKind = kind === "partial" ? "partial" : "full";
      blinkDuration = blinkKind === "partial" ? 0.18 : 0.22;
      pendingDoubleBlink = kind === "double";
      blinkCount++;
    },
    resize,
    setSuspended(flag) {
      manualSuspended = Boolean(flag);
      if (manualSuspended && scheduled) {
        cancelAnimationFrame(scheduled);
        scheduled = 0;
      } else if (!manualSuspended) {
        start();
      }
    },
    snapshot() {
      return {
        framesRendered,
        geometryBuildCount,
        fps: Number(fpsAvg.toFixed(1)),
        frameMs: Number(frameMsAvg.toFixed(2)),
        profile: activeProfile.name,
        ringCount,
        ringColor: ringColorOverride,
        eyeColor: eyeColorOverride,
        background: backgroundTheme,
        scale: scaleMultiplier,
        particleDensity,
        speedMultiplier,
        intensityMultiplier,
        expressiveIntensity,
        blinkRate,
        dynamism,
        expression: activeExpression.intent,
        gazeTarget: activeExpression.gazeTarget,
        gaze: { yaw: Number(curGazeYaw.toFixed(4)), pitch: Number(curGazePitch.toFixed(4)) },
        pupilScale: Number(curPupil.toFixed(4)),
        lidUpper: Number(Math.min(1.0, curLidUpper + blinkPhase * (1.0 - curLidUpper)).toFixed(4)),
        lidLower: Number(Math.min(0.95, curLidLower + blinkPhase * 0.58 * (1.0 - curLidLower)).toFixed(4)),
        blinkPhase: Number(blinkPhase.toFixed(4)),
        blinkCount,
        entityTilt: { z: Number(curTiltZ.toFixed(4)), x: Number(curTiltX.toFixed(4)) },
        rings: ringObjects.slice(0, ringCount).map((r) => ({
          id: r.spec.id,
          name: r.spec.name,
          radius: r.spec.r,
          q: r.q.map((v) => Number(v.toFixed(5))),
          activity: Number(r.activity.toFixed(3)),
        })),
      };
    },
  };

  window.__seraphOphanim = controller;
  return controller;
}
