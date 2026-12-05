/**
 * SERAPH 3D High Five FX — Mano ciber-holográfica 3D en Three.js saliendo de la pantalla.
 *
 * - Usa Three.js local vendoreado (./vendor/three.module.js), cero CDN externos.
 * - Cuando está en reposo consume 0% GPU/CPU (sin bucle RAF activo).
 * - Soporta dos fases interactivas:
 *   1) `enterWaitingPose({ timeoutMs })`: abre el portal de anillos SERAPH y espera la palma del usuario,
 *      siguiendo en vivo las coordenadas (x, y) de la mano detectada por MediaPipe.
 *   2) `triggerHighFive({ handX, handY, withAudio })`: lanza la mano 3D a lo largo de +Z hacia el cristal
 *      de la pantalla con perspectiva dramática, ondas de choque dorado-cian, partículas 3D y sonido de choque.
 */
import * as THREE from "./vendor/three/three.module.js";

let _sharedClapCtx = null;

function playHighFiveClapAudio() {
  try {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) return;
    if (!_sharedClapCtx || _sharedClapCtx.state === "closed") {
      _sharedClapCtx = new AudioCtx();
    }
    const ctx = _sharedClapCtx;
    if (ctx.state === "suspended") {
      ctx.resume().catch(() => {});
    }
    const now = ctx.currentTime;

    // 1. Palm slap crisp burst (bandpass white noise)
    const bufLen = Math.floor(ctx.sampleRate * 0.14);
    const noiseBuf = ctx.createBuffer(1, bufLen, ctx.sampleRate);
    const data = noiseBuf.getChannelData(0);
    for (let i = 0; i < bufLen; i++) {
      const env = Math.exp(-i / (ctx.sampleRate * 0.022));
      data[i] = (Math.random() * 2 - 1) * env;
    }
    const noiseSrc = ctx.createBufferSource();
    noiseSrc.buffer = noiseBuf;

    const bp1 = ctx.createBiquadFilter();
    bp1.type = "bandpass";
    bp1.frequency.setValueAtTime(1150, now);
    bp1.Q.setValueAtTime(1.1, now);

    const slapGain = ctx.createGain();
    slapGain.gain.setValueAtTime(0.001, now);
    slapGain.gain.linearRampToValueAtTime(0.68, now + 0.004);
    slapGain.gain.exponentialRampToValueAtTime(0.001, now + 0.13);

    noiseSrc.connect(bp1);
    bp1.connect(slapGain);
    slapGain.connect(ctx.destination);
    noiseSrc.start(now);

    // 2. Warm palm impact thump (low sine drop)
    const thumpOsc = ctx.createOscillator();
    const thumpGain = ctx.createGain();
    thumpOsc.type = "triangle";
    thumpOsc.frequency.setValueAtTime(165, now);
    thumpOsc.frequency.exponentialRampToValueAtTime(52, now + 0.11);
    thumpGain.gain.setValueAtTime(0.36, now);
    thumpGain.gain.exponentialRampToValueAtTime(0.001, now + 0.12);
    thumpOsc.connect(thumpGain);
    thumpGain.connect(ctx.destination);
    thumpOsc.start(now);
    thumpOsc.stop(now + 0.13);

    // 3. Subtle futuristic SERAPH harmonic shimmer
    for (const [freq, delay] of [[523.25, 0.01], [783.99, 0.035], [1046.5, 0.06]]) {
      const osc = ctx.createOscillator();
      const g = ctx.createGain();
      osc.type = "sine";
      osc.frequency.setValueAtTime(freq, now + delay);
      g.gain.setValueAtTime(0.0001, now + delay);
      g.gain.linearRampToValueAtTime(0.06, now + delay + 0.02);
      g.gain.exponentialRampToValueAtTime(0.0001, now + delay + 0.36);
      osc.connect(g);
      g.connect(ctx.destination);
      osc.start(now + delay);
      osc.stop(now + delay + 0.38);
    }
  } catch {}
}

function buildSeraphHand3D() {
  const root = new THREE.Group();

  const goldMat = new THREE.MeshStandardMaterial({
    color: 0xdba95c,
    metalness: 0.78,
    roughness: 0.24,
    emissive: 0x3b2307,
    emissiveIntensity: 0.35,
  });
  const darkArmorMat = new THREE.MeshStandardMaterial({
    color: 0x102836,
    metalness: 0.65,
    roughness: 0.32,
    emissive: 0x061b26,
    emissiveIntensity: 0.45,
  });
  const cyanGlowMat = new THREE.MeshStandardMaterial({
    color: 0x62f7e8,
    emissive: 0x3be8d6,
    emissiveIntensity: 1.55,
    roughness: 0.15,
    metalness: 0.1,
  });
  const goldGlowMat = new THREE.MeshStandardMaterial({
    color: 0xffd584,
    emissive: 0xf5b84c,
    emissiveIntensity: 1.25,
    roughness: 0.18,
    metalness: 0.25,
  });

  // Palma esculpida (cuerpo principal + almohadillas ergonómicas frontales)
  const handGroup = new THREE.Group();
  root.add(handGroup);

  const palmBase = new THREE.Mesh(new THREE.BoxGeometry(1.42, 1.52, 0.34), darkArmorMat);
  palmBase.position.set(0, 0, 0);
  handGroup.add(palmBase);

  // Marco metálico dorado de la palma
  const palmRimL = new THREE.Mesh(new THREE.CapsuleGeometry(0.14, 1.26, 6, 12), goldMat);
  palmRimL.position.set(-0.71, 0, 0.02);
  handGroup.add(palmRimL);
  const palmRimR = new THREE.Mesh(new THREE.CapsuleGeometry(0.14, 1.26, 6, 12), goldMat);
  palmRimR.position.set(0.71, 0, 0.02);
  handGroup.add(palmRimR);

  // Base de la muñeca + manguito SERAPH
  const wrist = new THREE.Mesh(new THREE.CylinderGeometry(0.56, 0.64, 0.56, 18), darkArmorMat);
  wrist.position.set(0, -1.0, -0.02);
  handGroup.add(wrist);
  const wristRing = new THREE.Mesh(new THREE.TorusGeometry(0.60, 0.055, 12, 32), goldMat);
  wristRing.rotation.x = Math.PI / 2;
  wristRing.position.set(0, -0.84, -0.02);
  handGroup.add(wristRing);
  const wristGlow = new THREE.Mesh(new THREE.TorusGeometry(0.59, 0.032, 10, 32), cyanGlowMat);
  wristGlow.rotation.x = Math.PI / 2;
  wristGlow.position.set(0, -1.04, -0.02);
  handGroup.add(wristGlow);

  // Emblema luminoso SERAPH Ophanim en el centro de la palma (mirando al usuario en +Z)
  const coreOuter = new THREE.Mesh(new THREE.TorusGeometry(0.42, 0.052, 12, 36), goldGlowMat);
  coreOuter.position.set(0, 0.02, 0.19);
  handGroup.add(coreOuter);
  const coreInner = new THREE.Mesh(new THREE.TorusGeometry(0.24, 0.036, 10, 28), cyanGlowMat);
  coreInner.position.set(0, 0.02, 0.21);
  handGroup.add(coreInner);
  const coreIris = new THREE.Mesh(new THREE.SphereGeometry(0.14, 18, 18), cyanGlowMat);
  coreIris.scale.set(1, 1, 0.5);
  coreIris.position.set(0, 0.02, 0.19);
  handGroup.add(coreIris);

  // 5 dedos articulados con pivote independiente para efecto elástico al chocar las cinco
  const fingerDefs = [
    // [x, y, z, angleZ, seg1Len, seg2Len, seg3Len, radius, isThumb]
    { name: "thumb", x: -0.78, y: -0.22, z: 0.05, rotZ: 0.72, l1: 0.50, l2: 0.42, l3: 0.34, r: 0.145, isThumb: true },
    { name: "index", x: -0.52, y: 0.78, z: 0.02, rotZ: 0.17, l1: 0.56, l2: 0.44, l3: 0.36, r: 0.132 },
    { name: "middle", x: -0.15, y: 0.85, z: 0.03, rotZ: 0.03, l1: 0.64, l2: 0.49, l3: 0.38, r: 0.138 },
    { name: "ring", x: 0.24, y: 0.80, z: 0.02, rotZ: -0.10, l1: 0.58, l2: 0.44, l3: 0.35, r: 0.130 },
    { name: "pinky", x: 0.58, y: 0.67, z: 0.00, rotZ: -0.25, l1: 0.45, l2: 0.35, l3: 0.30, r: 0.114 },
  ];

  const fingerPivots = [];
  for (const fd of fingerDefs) {
    const basePivot = new THREE.Group();
    basePivot.position.set(fd.x, fd.y, fd.z);
    basePivot.rotation.z = fd.rotZ;
    basePivot.userData.baseRotZ = fd.rotZ;
    handGroup.add(basePivot);

    // Nudillo base luminoso
    const j0 = new THREE.Mesh(new THREE.SphereGeometry(fd.r * 0.98, 12, 12), cyanGlowMat);
    basePivot.add(j0);

    // Falange proximal
    const p1 = new THREE.Mesh(new THREE.CapsuleGeometry(fd.r * 0.92, fd.l1, 6, 12), goldMat);
    p1.position.y = fd.l1 * 0.5 + fd.r * 0.45;
    basePivot.add(p1);

    // Articulación media
    const midPivot = new THREE.Group();
    midPivot.position.y = fd.l1 + fd.r * 0.95;
    basePivot.add(midPivot);

    const j1 = new THREE.Mesh(new THREE.SphereGeometry(fd.r * 0.88, 12, 12), cyanGlowMat);
    midPivot.add(j1);

    const p2 = new THREE.Mesh(new THREE.CapsuleGeometry(fd.r * 0.84, fd.l2, 6, 12), darkArmorMat);
    p2.position.y = fd.l2 * 0.5 + fd.r * 0.35;
    midPivot.add(p2);

    // Articulación distal + yema luminosa
    const distPivot = new THREE.Group();
    distPivot.position.y = fd.l2 + fd.r * 0.78;
    midPivot.add(distPivot);

    const j2 = new THREE.Mesh(new THREE.SphereGeometry(fd.r * 0.76, 10, 10), goldMat);
    distPivot.add(j2);

    const p3 = new THREE.Mesh(new THREE.CapsuleGeometry(fd.r * 0.75, fd.l3, 6, 12), goldMat);
    p3.position.y = fd.l3 * 0.5 + fd.r * 0.25;
    distPivot.add(p3);

    const tipPad = new THREE.Mesh(new THREE.SphereGeometry(fd.r * 0.72, 12, 12), cyanGlowMat);
    tipPad.position.set(0, fd.l3 + fd.r * 0.65, fd.r * 0.25);
    tipPad.scale.set(0.95, 0.95, 0.55);
    distPivot.add(tipPad);

    fingerPivots.push({ basePivot, midPivot, distPivot, isThumb: Boolean(fd.isThumb) });
  }

  // Portal dimensional Ophanim detrás de la mano
  const portalGroup = new THREE.Group();
  portalGroup.position.set(0, 0, -1.6);
  const portalRing1 = new THREE.Mesh(
    new THREE.TorusGeometry(2.05, 0.055, 14, 64),
    new THREE.MeshBasicMaterial({ color: 0xf4c46b, transparent: true, opacity: 0.72 })
  );
  const portalRing2 = new THREE.Mesh(
    new THREE.TorusGeometry(1.58, 0.04, 12, 56),
    new THREE.MeshBasicMaterial({ color: 0x52f2e2, transparent: true, opacity: 0.78 })
  );
  portalGroup.add(portalRing1, portalRing2);
  root.add(portalGroup);

  // 3 ondas de choque radiales al momento del impacto
  const shockwaves = [];
  for (let i = 0; i < 3; i++) {
    const mat = new THREE.MeshBasicMaterial({
      color: i % 2 === 0 ? 0x62f7e8 : 0xffd584,
      transparent: true,
      opacity: 0,
      side: THREE.DoubleSide,
    });
    const ring = new THREE.Mesh(new THREE.RingGeometry(0.75, 0.92, 48), mat);
    ring.position.set(0, 0.2, 2.75);
    ring.visible = false;
    root.add(ring);
    shockwaves.push({ mesh: ring, mat, delay: i * 0.065 });
  }

  // 48 chispas 3D que estallan desde la palma al chocar las cinco
  const SPARK_COUNT = 48;
  const sparkPos = new Float32Array(SPARK_COUNT * 3);
  const sparkVel = [];
  for (let i = 0; i < SPARK_COUNT; i++) {
    const ang = (i / SPARK_COUNT) * Math.PI * 2 + (Math.random() - 0.5) * 0.25;
    const spd = 2.8 + Math.random() * 5.6;
    sparkVel.push({
      vx: Math.cos(ang) * spd,
      vy: Math.sin(ang) * spd,
      vz: (Math.random() - 0.35) * 2.4,
    });
  }
  const sparkGeom = new THREE.BufferGeometry();
  sparkGeom.setAttribute("position", new THREE.BufferAttribute(sparkPos, 3));
  const sparkMat = new THREE.PointsMaterial({
    color: 0xffe49e,
    size: 0.19,
    transparent: true,
    opacity: 0,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
  });
  const sparks = new THREE.Points(sparkGeom, sparkMat);
  sparks.visible = false;
  root.add(sparks);

  return {
    root,
    handGroup,
    coreOuter,
    coreInner,
    coreIris,
    fingerPivots,
    portalGroup,
    portalRing1,
    portalRing2,
    shockwaves,
    sparks,
    sparkPos,
    sparkVel,
    sparkGeom,
    sparkMat,
  };
}

export function createHighFiveOverlay() {
  let host = null;
  let badge = null;
  let renderer = null;
  let scene = null;
  let camera = null;
  let rig = null;
  let rafId = 0;

  let mode = "idle"; // idle | waiting | clap
  let modeStartMs = 0;
  let waitingTimeoutId = 0;
  let clapFiredAudio = false;
  let totalClaps = 0;
  let lastClapAtMs = 0;

  // Posición objetivo normalizada [-1, 1] desde la mano del usuario en cámara (espejada)
  let targetNormX = 0;
  let targetNormY = 0;
  let smoothX = 0;
  let smoothY = 0;
  let activeClapWithAudio = true;

  function ensureMounted() {
    if (host && document.body.contains(host)) return true;
    host = document.createElement("div");
    host.id = "seraph-highfive-overlay";
    host.className = "seraph-highfive-overlay";
    host.hidden = true;
    host.setAttribute("aria-live", "polite");

    badge = document.createElement("div");
    badge.id = "seraph-highfive-badge";
    badge.className = "seraph-highfive-badge";
    host.append(badge);
    document.body.append(host);

    try {
      renderer = new THREE.WebGLRenderer({
        alpha: true,
        antialias: true,
        powerPreference: "high-performance",
      });
      renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.75));
      renderer.setSize(window.innerWidth, window.innerHeight);
      renderer.domElement.className = "seraph-highfive-canvas";
      host.prepend(renderer.domElement);

      scene = new THREE.Scene();
      camera = new THREE.PerspectiveCamera(52, window.innerWidth / Math.max(1, window.innerHeight), 0.1, 40);
      camera.position.set(0, 0.1, 4.9);

      const amb = new THREE.HemisphereLight(0xaefaf2, 0x162635, 1.25);
      scene.add(amb);
      const key = new THREE.DirectionalLight(0xffdca0, 2.2);
      key.position.set(2.5, 4.0, 6.0);
      scene.add(key);
      const rim = new THREE.DirectionalLight(0x4bf7e6, 1.85);
      rim.position.set(-3.5, -1.5, 3.0);
      scene.add(rim);

      rig = buildSeraphHand3D();
      scene.add(rig.root);

      window.addEventListener("resize", () => {
        if (!renderer || !camera) return;
        const w = window.innerWidth;
        const h = Math.max(1, window.innerHeight);
        camera.aspect = w / h;
        camera.updateProjectionMatrix();
        renderer.setSize(w, h);
      });
    } catch {
      renderer = null;
      rig = null;
    }
    return true;
  }

  function stopOverlay() {
    mode = "idle";
    clearTimeout(waitingTimeoutId);
    waitingTimeoutId = 0;
    if (rafId) {
      cancelAnimationFrame(rafId);
      rafId = 0;
    }
    if (host) {
      host.classList.remove("is-impact", "is-waiting", "is-clapping");
      host.hidden = true;
    }
  }

  function setFingerCurl(curlAmount, splayBoost = 0) {
    if (!rig) return;
    for (const f of rig.fingerPivots) {
      f.basePivot.rotation.x = curlAmount * 0.45;
      f.midPivot.rotation.x = curlAmount * 0.55;
      f.distPivot.rotation.x = curlAmount * 0.35;
      const baseZ = f.basePivot.userData.baseRotZ || 0;
      const dir = baseZ >= 0 ? 1 : -1;
      f.basePivot.rotation.z = baseZ + dir * splayBoost * (f.isThumb ? 0.18 : 0.08);
    }
  }

  function tick(nowMs) {
    if (mode === "idle") {
      rafId = 0;
      return;
    }
    rafId = requestAnimationFrame(tick);
    if (!renderer || !scene || !camera || !rig) return;

    const elapsedS = (nowMs - modeStartMs) / 1000.0;
    smoothX += (targetNormX - smoothX) * 0.18;
    smoothY += (targetNormY - smoothY) * 0.18;

    const worldX = smoothX * 1.45;
    const worldY = smoothY * 0.85;

    // Rotación constante de anillos del portal y núcleo de palma
    rig.portalRing1.rotation.z = elapsedS * 1.3;
    rig.portalRing2.rotation.z = -elapsedS * 2.1;
    rig.coreOuter.rotation.z = elapsedS * 1.8;
    rig.coreInner.rotation.z = -elapsedS * 2.7;

    if (mode === "waiting") {
      const emerge = Math.min(1, elapsedS / 0.35);
      const ease = 1 - Math.pow(1 - emerge, 3);
      const bob = Math.sin(elapsedS * 4.2) * 0.08;
      rig.handGroup.position.set(worldX, worldY + bob, -4.5 + ease * 3.15);
      rig.handGroup.rotation.set(0.06 * Math.sin(elapsedS * 2.4), -smoothX * 0.22, Math.sin(elapsedS * 3.1) * 0.08);
      rig.handGroup.scale.setScalar(0.85 + 0.15 * ease);
      rig.portalGroup.position.set(worldX, worldY, -2.2);
      rig.portalGroup.scale.setScalar(0.35 + 0.72 * ease);
      setFingerCurl(0.12 + 0.05 * Math.sin(elapsedS * 4), 0.15);
      rig.sparks.visible = false;
      for (const sw of rig.shockwaves) sw.mesh.visible = false;
      renderer.render(scene, camera);
      return;
    }

    if (mode === "clap") {
      // Coreografía 3D:
      // 0.00–0.24 s: Mano emerge y se proyecta VIOLENTAMENTE hacia +Z (saliendo hacia la cara del usuario)
      // 0.24 s:      IMPACTO ¡CHOCA ESOS CINCO! (sonido + ondas de choque + chispas + rebote elástico)
      // 0.24–0.92 s: Sostiene contacto brillante con pequeño saludo amigable
      // 0.92–1.45 s: Se retrae suavemente hacia el portal dimensional
      const IMPACT_T = 0.14;
      const HOLD_END_T = 0.86;
      const TOTAL_T = 1.38;

      if (elapsedS < IMPACT_T) {
        const p = elapsedS / IMPACT_T;
        const easeOutBack = 1 - Math.pow(1 - p, 3);
        const zPos = -3.8 + easeOutBack * 6.82; // -> +3.02 (muy cerca de cámara en z=4.9!)
        rig.handGroup.position.set(worldX, worldY - 0.12 * (1 - p), zPos);
        rig.handGroup.rotation.set(-0.22 * (1 - p), -smoothX * 0.16, -0.14 * (1 - p));
        rig.handGroup.scale.setScalar(0.75 + 0.42 * easeOutBack);
        rig.portalGroup.position.set(worldX, worldY, -1.8);
        rig.portalGroup.scale.setScalar(0.45 + 0.95 * easeOutBack);
        setFingerCurl(0.28 * (1 - p), p * 0.5);
      } else {
        if (!clapFiredAudio) {
          clapFiredAudio = true;
          if (activeClapWithAudio) playHighFiveClapAudio();
          host?.classList.add("is-impact");
          // Inicializar chispas en el punto de contacto de la palma
          for (let i = 0; i < rig.sparkVel.length; i++) {
            rig.sparkPos[i * 3] = worldX + (Math.random() - 0.5) * 0.5;
            rig.sparkPos[i * 3 + 1] = worldY + 0.15 + (Math.random() - 0.5) * 0.5;
            rig.sparkPos[i * 3 + 2] = 2.92;
          }
          rig.sparkGeom.attributes.position.needsUpdate = true;
          rig.sparks.visible = true;
        }
        const postS = elapsedS - IMPACT_T;

        if (elapsedS < HOLD_END_T) {
          // Rebote elástico de choque + leve gesto de celebración
          const recoil = Math.exp(-postS * 11) * Math.sin(postS * 28) * 0.28;
          const wave = Math.sin(postS * 10) * 0.08 * Math.min(1, postS * 3);
          rig.handGroup.position.set(worldX, worldY, 2.98 - recoil);
          rig.handGroup.rotation.set(-0.18 * Math.exp(-postS * 7), -smoothX * 0.12, wave);
          rig.handGroup.scale.setScalar(1.18 + 0.08 * Math.exp(-postS * 9));
          setFingerCurl(-0.28 * Math.exp(-postS * 6), 0.75 * Math.exp(-postS * 3));
          rig.portalGroup.scale.setScalar(1.38 - 0.2 * Math.min(1, postS));
        } else if (elapsedS < TOTAL_T) {
          const r = (elapsedS - HOLD_END_T) / (TOTAL_T - HOLD_END_T);
          const easeIn = r * r * r;
          rig.handGroup.position.set(worldX, worldY, 2.98 - easeIn * 8.4);
          rig.handGroup.rotation.set(0.25 * easeIn, 0, 0.22 * easeIn);
          rig.handGroup.scale.setScalar(Math.max(0.05, 1.18 * (1 - 0.75 * easeIn)));
          rig.portalGroup.scale.setScalar(Math.max(0.01, 1.18 * (1 - easeIn)));
          setFingerCurl(0.35 * easeIn, 0);
        } else {
          stopOverlay();
          return;
        }

        // Animar ondas de choque radiales
        for (const sw of rig.shockwaves) {
          const t = postS - sw.delay;
          if (t > 0 && t < 0.65) {
            const k = t / 0.65;
            sw.mesh.visible = true;
            sw.mesh.position.set(worldX, worldY + 0.1, 2.95);
            sw.mesh.scale.setScalar(0.55 + k * 4.4);
            sw.mat.opacity = (1 - k) * 0.88;
          } else {
            sw.mesh.visible = false;
            sw.mat.opacity = 0;
          }
        }

        // Animar partículas de chispa 3D
        if (postS < 0.85) {
          const dt = 0.016;
          const fade = Math.max(0, 1 - postS / 0.85);
          for (let i = 0; i < rig.sparkVel.length; i++) {
            const v = rig.sparkVel[i];
            rig.sparkPos[i * 3] += v.vx * dt * (0.4 + 0.6 * fade);
            rig.sparkPos[i * 3 + 1] += v.vy * dt * (0.4 + 0.6 * fade);
            rig.sparkPos[i * 3 + 2] += v.vz * dt;
          }
          rig.sparkGeom.attributes.position.needsUpdate = true;
          rig.sparkMat.opacity = fade * 0.95;
          rig.sparks.visible = true;
        } else {
          rig.sparks.visible = false;
        }
      }

      renderer.render(scene, camera);
    }
  }

  function startLoop() {
    if (!rafId) rafId = requestAnimationFrame(tick);
  }

  function updateHandTarget(normX, normY) {
    // normX/normY en [0, 1] desde MediaPipe -> espejado horizontalmente para sensación de espejo natural
    if (Number.isFinite(normX)) {
      targetNormX = Math.max(-0.85, Math.min(0.85, (0.5 - normX) * 2.0));
    }
    if (Number.isFinite(normY)) {
      targetNormY = Math.max(-0.7, Math.min(0.7, (0.5 - normY) * 1.8));
    }
  }

  function enterWaitingPose({ timeoutMs = 7500, label = "✋ ¡Choca esos cinco! Muestra tu palma a la cámara…" } = {}) {
    ensureMounted();
    clearTimeout(waitingTimeoutId);
    mode = "waiting";
    modeStartMs = performance.now();
    host.hidden = false;
    host.classList.remove("is-impact", "is-clapping");
    host.classList.add("is-waiting");
    if (badge) badge.textContent = label;
    startLoop();
    waitingTimeoutId = setTimeout(() => {
      if (mode === "waiting") stopOverlay();
    }, timeoutMs);
  }

  function triggerHighFive({ handX = null, handY = null, withAudio = true, label = "✋ ¡CHOCA ESOS CINCO!" } = {}) {
    ensureMounted();
    clearTimeout(waitingTimeoutId);
    waitingTimeoutId = 0;
    if (handX != null || handY != null) updateHandTarget(handX ?? 0.5, handY ?? 0.5);
    else {
      targetNormX = 0;
      targetNormY = 0;
    }
    activeClapWithAudio = Boolean(withAudio);
    clapFiredAudio = false;
    mode = "clap";
    modeStartMs = performance.now();
    totalClaps += 1;
    lastClapAtMs = Date.now();
    host.hidden = false;
    host.classList.remove("is-waiting", "is-impact");
    host.classList.add("is-clapping");
    if (badge) badge.textContent = label;
    startLoop();
    return {
      ok: true,
      mode: "clap",
      webgl: Boolean(renderer),
      totalClaps,
      lastClapAtMs,
    };
  }

  function prewarm() {
    ensureMounted();
    if (renderer && scene && camera && mode === "idle") {
      try { renderer.render(scene, camera); } catch {}
    }
  }

  return {
    prewarm,
    enterWaitingPose,
    triggerHighFive,
    updateHandTarget,
    stop: stopOverlay,
    isWaiting: () => mode === "waiting",
    isActive: () => mode !== "idle",
    getStatus: () => ({
      mode,
      webgl: Boolean(renderer),
      totalClaps,
      lastClapAtMs,
    }),
  };
}
