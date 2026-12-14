/**
 * Motor gráfico tridimensional WebGL (Three.js) de SERAPH Neural Archive — Ophanim Cognitive Nexus.
 *
 * - SERAPH EYE 3D con shader GLSL procedimental (iris fibroso, pupila reactiva, reflejos corneales, halo celestial).
 * - Anillos orbitales tridimensionales intersecados con segmentos y ojos estilizados de Ophanim.
 * - InstancedMesh escalable (100 a 10.000+ nodos en 2–3 draw calls).
 * - Filamentos curvos Bézier 3D diferenciando relaciones verificadas, propuestas IA y raíces dendríticas.
 * - Pulsos luminosos de actividad cognitiva disparados únicamente por eventos reales del sistema.
 * - Etiquetas proyectadas con anti-colisión en espacio pantalla para evitar superposiciones.
 * - Perfiles Eco / Balanced / Cinematic + Animaciones reducidas + pausa automática al ocultarse.
 */
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import {
  ClusterAnchor,
  computeLayout3D,
  domainOrbitalStation,
  Edge3DRecord,
  Layout3DResult,
  Node3DRecord,
} from "./layouts3d";
import {
  ArchiveNode,
  ArchiveViewMode,
  CompetencyTreeData,
  GraphicsQuality,
  GraphSnapshot,
  MACRO_DOMAIN_LIST,
  NEXUS_PALETTE,
  OphanimGestureBridge,
  ResearchTreeData,
  resolveMacroDomain,
  TimelineItem,
} from "./types";

export interface ScenePerfMetrics {
  fps: number;
  renderedNodes: number;
  totalNodes: number;
  truncated: boolean;
  edgeCount: number;
  drawCalls: number;
  quality: GraphicsQuality;
  paused: boolean;
}

export interface Ophanim3DCallbacks {
  onSelectNode: (id: string | null) => void;
  onOpenNote: (relPath: string) => void;
  onEyeClick: () => void;
  onMetrics?: (m: ScenePerfMetrics) => void;
}

interface ActivePulse {
  from: THREE.Vector3;
  via: THREE.Vector3;
  to: THREE.Vector3;
  color: THREE.Color;
  t: number;
  speed: number;
}

const EYE_VERTEX_SHADER = `
varying vec3 vNormal;
varying vec3 vLocal;
varying vec3 vViewPos;
void main() {
  vLocal = normalize(position);
  vNormal = normalize(normalMatrix * normal);
  vec4 mv = modelViewMatrix * vec4(position, 1.0);
  vViewPos = -mv.xyz;
  gl_Position = projectionMatrix * mv;
}
`;

const EYE_FRAGMENT_SHADER = `
uniform float uTime;
uniform float uConnected;
uniform float uPulse;
uniform float uAlert;
uniform vec3 uAccent;
varying vec3 vNormal;
varying vec3 vLocal;
varying vec3 vViewPos;

void main() {
  vec3 N = normalize(vNormal);
  vec3 V = normalize(vViewPos);
  vec3 L = normalize(vec3(-0.35, 0.55, 0.78));
  vec3 R = reflect(-V, N);
  float diffuse = max(0.0, dot(N, L));
  float rim = pow(1.0 - max(0.0, dot(N, V)), 2.6);

  // Coordenada radial frontal del globo ocular
  vec3 le = normalize(vLocal);
  float radAng = acos(clamp(le.z, -1.0, 1.0));
  float q = radAng / 0.96;
  float pupilEdge = mix(0.27, 0.34, 0.5 + 0.5 * sin(uTime * 1.1)) - uPulse * 0.04;

  vec3 sclera = mix(vec3(0.06, 0.08, 0.16), vec3(0.16, 0.12, 0.28), rim);
  vec3 accent = mix(vec3(0.45, 0.50, 0.68), uAccent, 0.45 + 0.55 * uConnected);
  accent = mix(accent, vec3(0.95, 0.26, 0.26), uAlert);

  vec3 color = sclera * (0.55 + 0.55 * diffuse);

  if (q < 0.96) {
    float ang = atan(le.y, le.x);
    float fibers = 0.5 + 0.5 * sin(ang * 32.0 + q * 9.0 + uTime * 0.45) * cos(ang * 15.0 - q * 5.0);
    vec3 irisInner = mix(vec3(0.12, 0.55, 0.92), accent * 1.25, 0.5 + 0.35 * fibers);
    vec3 irisOuter = mix(vec3(0.32, 0.16, 0.68), vec3(0.91, 0.84, 1.0), 0.32 * fibers);
    vec3 irisCol = mix(irisInner, irisOuter, smoothstep(0.32, 0.92, q));

    // Anillo dorado sutil de telemetría interna del Ophanim
    float goldRing = exp(-120.0 * pow(q - 0.68, 2.0));
    irisCol += vec3(0.98, 0.78, 0.28) * goldRing * (0.45 + uPulse * 0.55);

    float irisMask = 1.0 - smoothstep(0.84, 0.96, q);
    color = mix(color, irisCol * (0.65 + 0.45 * diffuse), irisMask);

    // Pupila profunda
    float pupilMask = 1.0 - smoothstep(pupilEdge - 0.03, pupilEdge + 0.025, q);
    vec3 pupilCol = vec3(0.015, 0.02, 0.045) + accent * (0.08 + uPulse * 0.22);
    color = mix(color, pupilCol, pupilMask);

    // Halo fino alrededor de la pupila
    float pupRim = exp(-170.0 * pow(q - (pupilEdge + 0.03), 2.0));
    color += vec3(0.91, 0.84, 1.0) * pupRim * (0.5 + uPulse * 0.6);
  }

  // Doble reflejo especular corneal + fresnel celestial
  float glint1 = pow(max(0.0, dot(R, normalize(vec3(-0.28, 0.42, 0.86)))), 110.0);
  float glint2 = pow(max(0.0, dot(R, normalize(vec3(0.36, -0.24, 0.88)))), 72.0) * 0.45;
  color += vec3(0.97, 0.99, 1.0) * (glint1 + glint2);
  color += accent * rim * (0.68 + uPulse * 0.55);

  gl_FragColor = vec4(color, 1.0);
}
`;

export class Ophanim3DScene {
  private renderer: THREE.WebGLRenderer;
  private scene: THREE.Scene;
  private camera: THREE.PerspectiveCamera;
  private controls: OrbitControls;
  private raycaster = new THREE.Raycaster();
  private pointerNdc = new THREE.Vector2();

  private labelLayer: HTMLDivElement;
  private labelPool: HTMLDivElement[] = [];
  private resizeObserver: ResizeObserver | null = null;
  private rafId: number | null = null;
  private running = false;
  private dirtyFrame = true;
  private lastFrameMs = 0;
  private fpsAccum = 0;
  private fpsFrames = 0;
  private currentFps = 60;
  private elapsed = 0;

  // Grupos estructurales de la escena
  private eyeGroup = new THREE.Group();
  private eyeMesh!: THREE.Mesh;
  private eyeUniforms!: {
    uTime: { value: number };
    uConnected: { value: number };
    uPulse: { value: number };
    uAlert: { value: number };
    uAccent: { value: THREE.Color };
  };
  private ringsGroup = new THREE.Group();
  private ringMeshes: THREE.Object3D[] = [];
  private dustPoints: THREE.Points | null = null;
  private knowledgeGroup = new THREE.Group();

  // InstancedMesh de nodos y filamentos
  private nodeInstMesh: THREE.InstancedMesh | null = null;
  private haloInstMesh: THREE.InstancedMesh | null = null;
  private contraInstMesh: THREE.InstancedMesh | null = null;
  private contraIndexToId: string[] = [];
  private filamentLines: THREE.LineSegments | null = null;
  private dendriteLines: THREE.LineSegments | null = null;
  private highlightLines: THREE.LineSegments | null = null;
  private pulseGroup = new THREE.Group();
  private pulseMesh: THREE.InstancedMesh | null = null;
  private activePulses: ActivePulse[] = [];

  // Estado lógico y de datos
  private mode: ArchiveViewMode = "ophanim";
  private quality: GraphicsQuality = "balanced";
  private reducedMotion = false;
  private showLabels = true;
  private domainFilter = "all";
  private stateFilter = "all";
  private maxNodes = 1500;
  private neighborsOnly = false;
  private selectedId: string | null = null;
  private hoveredId: string | null = null;
  private searchHitIds: Set<string> = new Set();
  private seraphConnected = false;

  private graphData: GraphSnapshot | null = null;
  private researchData: ResearchTreeData | null = null;
  private competencyData: CompetencyTreeData | null = null;
  private timelineData: TimelineItem[] = [];

  private layout: Layout3DResult = {
    nodes: [],
    edges: [],
    dendrites: [],
    clusters: [],
    totalBeforeCap: 0,
    truncated: false,
  };
  private nodeById: Map<string, Node3DRecord> = new Map();
  private nodeIndexById: Map<string, number> = new Map();

  // Transición suave de cámara
  private camTween: {
    active: boolean;
    t: number;
    duration: number;
    fromPos: THREE.Vector3;
    toPos: THREE.Vector3;
    fromTarget: THREE.Vector3;
    toTarget: THREE.Vector3;
  } = {
    active: false,
    t: 0,
    duration: 0.7,
    fromPos: new THREE.Vector3(),
    toPos: new THREE.Vector3(),
    fromTarget: new THREE.Vector3(),
    toTarget: new THREE.Vector3(),
  };

  private pointerDownPos = { x: 0, y: 0 };
  private onVisChangeBound: () => void;

  constructor(private host: HTMLElement, private callbacks: Ophanim3DCallbacks) {
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(NEXUS_PALETTE.deepBackground);
    this.scene.fog = new THREE.FogExp2(0x05060d, 0.0042);

    const rect = this.host.getBoundingClientRect();
    const w = Math.max(320, rect.width || 800);
    const h = Math.max(240, rect.height || 560);

    this.camera = new THREE.PerspectiveCamera(50, w / h, 0.2, 420);
    this.camera.position.set(0, 16, 58);

    this.renderer = new THREE.WebGLRenderer({
      antialias: true,
      alpha: false,
      powerPreference: "high-performance",
    });
    this.renderer.setSize(w, h, false);
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
    this.renderer.domElement.className = "seraph-webgl-canvas";
    this.host.appendChild(this.renderer.domElement);

    this.labelLayer = document.createElement("div");
    this.labelLayer.className = "seraph-label-layer";
    this.host.appendChild(this.labelLayer);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.075;
    this.controls.minDistance = 7;
    this.controls.maxDistance = 160;
    this.controls.rotateSpeed = 0.72;
    this.controls.zoomSpeed = 0.92;
    this.controls.addEventListener("change", () => {
      this.dirtyFrame = true;
    });

    // Iluminación espacial sobria y cinematográfica
    const amb = new THREE.AmbientLight(0xd8ccf8, 0.55);
    this.scene.add(amb);
    const keyLight = new THREE.PointLight(0xa855f7, 2.2, 160);
    keyLight.position.set(0, 8, 12);
    this.scene.add(keyLight);
    const rimLight = new THREE.DirectionalLight(0x38bdf8, 0.85);
    rimLight.position.set(-22, 26, -18);
    this.scene.add(rimLight);

    this.buildSeraphEye();
    this.buildOphanimRings();
    this.buildAmbientDust();
    this.buildPulseMesh();

    this.scene.add(this.eyeGroup);
    this.scene.add(this.ringsGroup);
    this.scene.add(this.knowledgeGroup);
    this.scene.add(this.pulseGroup);

    this.bindEvents();
    this.resizeObserver = new ResizeObserver(() => this.handleResize());
    this.resizeObserver.observe(this.host);

    this.onVisChangeBound = () => {
      if (document.hidden) {
        this.pause();
      } else if (this.host.isConnected) {
        this.start();
      }
    };
    document.addEventListener("visibilitychange", this.onVisChangeBound);
  }

  private buildSeraphEye(): void {
    this.eyeUniforms = {
      uTime: { value: 0 },
      uConnected: { value: 0 },
      uPulse: { value: 0 },
      uAlert: { value: 0 },
      uAccent: { value: new THREE.Color(NEXUS_PALETTE.primaryEnergy) },
    };

    const eyeGeo = new THREE.SphereGeometry(3.15, 40, 32);
    const eyeMat = new THREE.ShaderMaterial({
      uniforms: this.eyeUniforms,
      vertexShader: EYE_VERTEX_SHADER,
      fragmentShader: EYE_FRAGMENT_SHADER,
    });
    this.eyeMesh = new THREE.Mesh(eyeGeo, eyeMat);
    this.eyeMesh.userData = { isSeraphEye: true };
    this.eyeGroup.add(this.eyeMesh);

    // Halo volumétrico concéntrico alrededor del núcleo SERAPH
    const auraGeo = new THREE.SphereGeometry(4.05, 28, 24);
    const auraMat = new THREE.MeshBasicMaterial({
      color: new THREE.Color(NEXUS_PALETTE.primaryEnergy),
      transparent: true,
      opacity: 0.14,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      side: THREE.BackSide,
    });
    const aura = new THREE.Mesh(auraGeo, auraMat);
    this.eyeGroup.add(aura);

    // Anillo dorado fino abrazando el ojo
    const irisHaloGeo = new THREE.TorusGeometry(4.5, 0.055, 12, 72);
    const irisHaloMat = new THREE.MeshBasicMaterial({
      color: new THREE.Color(NEXUS_PALETTE.research),
      transparent: true,
      opacity: 0.52,
      blending: THREE.AdditiveBlending,
    });
    const irisHalo = new THREE.Mesh(irisHaloGeo, irisHaloMat);
    irisHalo.rotation.x = Math.PI * 0.36;
    this.eyeGroup.add(irisHalo);
  }

  private buildOphanimRings(): void {
    const configs = [
      { r: 11.0, tube: 0.085, color: NEXUS_PALETTE.primaryEnergy, rx: 0.42, ry: 0.25, rz: 0.15, eyes: 12 },
      { r: 14.4, tube: 0.075, color: NEXUS_PALETTE.secondaryFilaments, rx: -0.58, ry: 0.65, rz: -0.22, eyes: 16 },
      { r: 17.8, tube: 0.06, color: NEXUS_PALETTE.research, rx: 0.92, ry: -0.35, rz: 0.48, eyes: 18 },
    ];

    const miniEyeGeo = new THREE.SphereGeometry(0.19, 10, 8);
    const miniEyeMat = new THREE.MeshBasicMaterial({
      color: new THREE.Color(NEXUS_PALETTE.seraphCore),
      transparent: true,
      opacity: 0.78,
      blending: THREE.AdditiveBlending,
    });

    for (const cfg of configs) {
      const holder = new THREE.Group();
      holder.rotation.set(cfg.rx, cfg.ry, cfg.rz);

      const torusGeo = new THREE.TorusGeometry(cfg.r, cfg.tube, 12, 96);
      const torusMat = new THREE.MeshBasicMaterial({
        color: new THREE.Color(cfg.color),
        transparent: true,
        opacity: 0.34,
        blending: THREE.AdditiveBlending,
      });
      holder.add(new THREE.Mesh(torusGeo, torusMat));

      // Segundo aro fino discontinuo de telemetría orbital
      const ticks: number[] = [];
      const tickCount = 64;
      for (let i = 0; i < tickCount; i++) {
        const a = (i / tickCount) * Math.PI * 2;
        const r1 = cfg.r + 0.22;
        const r2 = cfg.r + (i % 4 === 0 ? 0.62 : 0.36);
        ticks.push(Math.cos(a) * r1, Math.sin(a) * r1, 0, Math.cos(a) * r2, Math.sin(a) * r2, 0);
      }
      const tickGeo = new THREE.BufferGeometry();
      tickGeo.setAttribute("position", new THREE.Float32BufferAttribute(ticks, 3));
      const tickMat = new THREE.LineBasicMaterial({
        color: new THREE.Color(cfg.color),
        transparent: true,
        opacity: 0.28,
      });
      holder.add(new THREE.LineSegments(tickGeo, tickMat));

      // Pequeños ojos estilizados montados sobre el anillo (identidad Ophanim)
      const eyesInst = new THREE.InstancedMesh(miniEyeGeo, miniEyeMat, cfg.eyes);
      const dummy = new THREE.Object3D();
      for (let i = 0; i < cfg.eyes; i++) {
        const a = (i / cfg.eyes) * Math.PI * 2;
        dummy.position.set(Math.cos(a) * cfg.r, Math.sin(a) * cfg.r, 0);
        dummy.scale.set(1.25, 0.72, 0.72);
        dummy.rotation.set(0, 0, a + Math.PI / 2);
        dummy.updateMatrix();
        eyesInst.setMatrixAt(i, dummy.matrix);
      }
      eyesInst.instanceMatrix.needsUpdate = true;
      holder.add(eyesInst);

      this.ringMeshes.push(holder);
      this.ringsGroup.add(holder);
    }

    // 12 estaciones orbitales de macro-dominios cognitivos (4 por anillo, anclaje estable)
    const stGeo = new THREE.OctahedronGeometry(0.36, 0);
    for (const md of MACRO_DOMAIN_LIST) {
      const [sx, sy, sz] = domainOrbitalStation(md.id);
      const stMat = new THREE.MeshBasicMaterial({
        color: new THREE.Color(md.color),
        transparent: true,
        opacity: 0.72,
        blending: THREE.AdditiveBlending,
      });
      const stMesh = new THREE.Mesh(stGeo, stMat);
      stMesh.position.set(sx, sy, sz);
      this.ringsGroup.add(stMesh);
    }
  }

  private buildAmbientDust(): void {
    if (this.dustPoints) {
      this.scene.remove(this.dustPoints);
      this.dustPoints.geometry.dispose();
      (this.dustPoints.material as THREE.Material).dispose();
      this.dustPoints = null;
    }
    const count = this.quality === "cinematic" ? 850 : this.quality === "balanced" ? 380 : 120;
    const positions = new Float32Array(count * 3);
    const colors = new Float32Array(count * 3);
    const c1 = new THREE.Color(NEXUS_PALETTE.secondaryFilaments);
    const c2 = new THREE.Color(NEXUS_PALETTE.seraphCore);

    for (let i = 0; i < count; i++) {
      // Colocar partículas ambientales claramente fuera de la esfera central para no confundirlas con nodos reales
      const u = ((i * 2654435761) >>> 0) / 4294967296;
      const v = (((i + 17) * 2246822519) >>> 0) / 4294967296;
      const theta = u * Math.PI * 2;
      const phi = Math.acos(2 * v - 1);
      const r = 46 + ((i * 37) % 85);
      positions[i * 3] = Math.sin(phi) * Math.cos(theta) * r;
      positions[i * 3 + 1] = Math.cos(phi) * r * 0.72;
      positions[i * 3 + 2] = Math.sin(phi) * Math.sin(theta) * r;

      const mixC = i % 3 === 0 ? c2 : c1;
      colors[i * 3] = mixC.r;
      colors[i * 3 + 1] = mixC.g;
      colors[i * 3 + 2] = mixC.b;
    }

    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    geo.setAttribute("color", new THREE.BufferAttribute(colors, 3));
    const mat = new THREE.PointsMaterial({
      size: this.quality === "cinematic" ? 0.42 : 0.34,
      vertexColors: true,
      transparent: true,
      opacity: this.quality === "eco" ? 0.22 : 0.38,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    this.dustPoints = new THREE.Points(geo, mat);
    this.scene.add(this.dustPoints);
  }

  private buildPulseMesh(): void {
    const geo = new THREE.SphereGeometry(0.42, 10, 8);
    const mat = new THREE.MeshBasicMaterial({
      color: 0xffffff,
      transparent: true,
      opacity: 0.95,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    this.pulseMesh = new THREE.InstancedMesh(geo, mat, 48);
    this.pulseMesh.count = 0;
    this.pulseGroup.add(this.pulseMesh);
  }

  private bindEvents(): void {
    const dom = this.renderer.domElement;
    dom.addEventListener("pointerdown", (e) => {
      this.pointerDownPos = { x: e.clientX, y: e.clientY };
      this.camTween.active = false;
    });

    dom.addEventListener("pointermove", (e) => {
      const rect = dom.getBoundingClientRect();
      this.pointerNdc.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      this.pointerNdc.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
      const hit = this.raycastId(this.pointerNdc.x, this.pointerNdc.y);
      const next = hit === "__seraph_eye__" ? null : hit;
      if (next !== this.hoveredId) {
        this.hoveredId = next;
        dom.style.cursor = hit ? "pointer" : "grab";
        this.rebuildHighlightEdges();
        this.dirtyFrame = true;
      }
    });

    dom.addEventListener("pointerup", (e) => {
      if (e.button !== 0) return;
      if (Math.hypot(e.clientX - this.pointerDownPos.x, e.clientY - this.pointerDownPos.y) > 5) return;
      const rect = dom.getBoundingClientRect();
      const nx = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      const ny = -((e.clientY - rect.top) / rect.height) * 2 + 1;
      const hit = this.raycastId(nx, ny);
      if (hit === "__seraph_eye__") {
        this.selectedId = null;
        this.rebuildHighlightEdges();
        this.callbacks.onEyeClick();
        this.dirtyFrame = true;
        return;
      }
      this.selectedId = hit;
      this.rebuildHighlightEdges();
      this.callbacks.onSelectNode(hit);
      this.dirtyFrame = true;
    });

    dom.addEventListener("dblclick", (e) => {
      const rect = dom.getBoundingClientRect();
      const nx = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      const ny = -((e.clientY - rect.top) / rect.height) * 2 + 1;
      const hit = this.raycastId(nx, ny);
      if (hit && hit !== "__seraph_eye__") {
        const nd = this.nodeById.get(hit);
        if (nd?.rel_path) this.callbacks.onOpenNote(nd.rel_path);
      }
    });
  }

  private raycastId(ndcX: number, ndcY: number): string | null {
    this.raycaster.setFromCamera(new THREE.Vector2(ndcX, ndcY), this.camera);
    const targets: THREE.Object3D[] = [];
    if (this.eyeGroup.visible) targets.push(this.eyeMesh);
    if (this.nodeInstMesh && this.nodeInstMesh.count > 0) targets.push(this.nodeInstMesh);
    if (this.contraInstMesh && this.contraInstMesh.count > 0) targets.push(this.contraInstMesh);

    const hits = this.raycaster.intersectObjects(targets, false);
    if (!hits.length) return null;
    const first = hits[0];
    if (first.object === this.eyeMesh) return "__seraph_eye__";
    if (first.object === this.contraInstMesh && typeof first.instanceId === "number") {
      return this.contraIndexToId[first.instanceId] ?? null;
    }
    if (first.object === this.nodeInstMesh && typeof first.instanceId === "number") {
      return this.layout.nodes[first.instanceId]?.id ?? null;
    }
    return null;
  }

  getGestureBridge(): OphanimGestureBridge {
    return {
      applyOrbitDelta: (dx: number, dy: number) => {
        const offset = this.camera.position.clone().sub(this.controls.target);
        const sph = new THREE.Spherical().setFromVector3(offset);
        sph.theta -= dx * 0.015;
        sph.phi = Math.max(0.15, Math.min(Math.PI - 0.15, sph.phi - dy * 0.015));
        offset.setFromSpherical(sph);
        this.camera.position.copy(this.controls.target).add(offset);
        this.controls.update();
        this.dirtyFrame = true;
      },
      applyZoomDelta: (dz: number) => {
        const offset = this.camera.position.clone().sub(this.controls.target);
        const nextLen = Math.max(7, Math.min(155, offset.length() * (1 + dz * 0.08)));
        offset.setLength(nextLen);
        this.camera.position.copy(this.controls.target).add(offset);
        this.controls.update();
        this.dirtyFrame = true;
      },
      applyPanDelta: (dx: number, dy: number) => {
        const move = new THREE.Vector3(dx * 0.12, -dy * 0.12, 0).applyQuaternion(this.camera.quaternion);
        this.camera.position.add(move);
        this.controls.target.add(move);
        this.controls.update();
        this.dirtyFrame = true;
      },
      selectAtNdc: (ndcX: number, ndcY: number) => {
        const hit = this.raycastId(ndcX, ndcY);
        if (hit && hit !== "__seraph_eye__") {
          this.selectedId = hit;
          this.rebuildHighlightEdges();
          this.callbacks.onSelectNode(hit);
          this.dirtyFrame = true;
        }
        return hit;
      },
    };
  }

  setMode(mode: ArchiveViewMode): void {
    if (this.mode === mode) return;
    this.mode = mode;
    this.neighborsOnly = false;
    this.rebuildSceneGeometry(true);
    this.resetCamera();
  }

  setQuality(quality: GraphicsQuality): void {
    if (this.quality === quality) return;
    this.quality = quality;
    const dpr = window.devicePixelRatio || 1;
    this.renderer.setPixelRatio(Math.min(dpr, quality === "cinematic" ? 2 : quality === "balanced" ? 1.5 : 1));
    this.buildAmbientDust();
    this.rebuildSceneGeometry(false);
    this.dirtyFrame = true;
  }

  setReducedMotion(reduced: boolean): void {
    this.reducedMotion = Boolean(reduced);
    this.dirtyFrame = true;
  }

  setShowLabels(show: boolean): void {
    this.showLabels = Boolean(show);
    if (!this.showLabels) {
      for (const el of this.labelPool) el.style.display = "none";
    }
    this.dirtyFrame = true;
  }

  setDomainFilter(domain: string): void {
    const next = domain || "all";
    if (this.domainFilter !== next) {
      this.domainFilter = next;
      this.rebuildSceneGeometry(false);
      if (next !== "all") this.focusDomain(next);
    }
  }

  setStateFilter(state: string): void {
    const next = state || "all";
    if (this.stateFilter !== next) {
      this.stateFilter = next;
      this.rebuildSceneGeometry(false);
    }
  }

  setMaxNodes(n: number): void {
    this.maxNodes = Math.max(80, Math.min(12000, Math.round(n)));
    this.rebuildSceneGeometry(false);
  }

  setSeraphConnected(connected: boolean): void {
    this.seraphConnected = connected;
    this.eyeUniforms.uConnected.value = connected ? 1 : 0;
    this.dirtyFrame = true;
  }

  setSearchHighlights(ids: string[]): void {
    this.searchHitIds = new Set(ids);
    if (ids.length > 0) {
      this.triggerActivityPulse("search", ids.slice(0, 6));
    }
    this.updateNodeColors();
    this.dirtyFrame = true;
  }

  toggleNeighborsIsolation(): boolean {
    this.neighborsOnly = !this.neighborsOnly;
    this.rebuildSceneGeometry(false);
    return this.neighborsOnly;
  }

  setData(payload: {
    graph?: GraphSnapshot | null;
    research?: ResearchTreeData | null;
    competencies?: CompetencyTreeData | null;
    timeline?: TimelineItem[];
  }): void {
    if (payload.graph !== undefined) this.graphData = payload.graph;
    if (payload.research !== undefined) this.researchData = payload.research;
    if (payload.competencies !== undefined) this.competencyData = payload.competencies;
    if (payload.timeline !== undefined) this.timelineData = payload.timeline;
    this.rebuildSceneGeometry(false);
  }

  /** Actualización incremental sin perder posición de cámara ni desplazar nodos existentes */
  applyIncrementalDelta(delta: {
    addedNodes?: ArchiveNode[];
    updatedNodes?: ArchiveNode[];
    removedIds?: string[];
    addedEdges?: Array<{ source: string; target: string; relation: string; ai_proposed?: boolean; verified?: boolean }>;
  }): void {
    if (!this.graphData) return;
    let changed = false;
    const byId = new Map(this.graphData.nodes.map((n) => [n.id, n]));
    const pulseIds: string[] = [];

    for (const rid of delta.removedIds ?? []) {
      if (byId.delete(rid)) changed = true;
    }
    for (const nd of delta.updatedNodes ?? []) {
      if (nd?.id) {
        const prev = byId.get(nd.id);
        byId.set(nd.id, { ...(prev ?? nd), ...nd, degree: prev?.degree ?? nd.degree ?? 1 });
        pulseIds.push(nd.id);
        changed = true;
      }
    }
    for (const nd of delta.addedNodes ?? []) {
      if (nd?.id && !byId.has(nd.id)) {
        byId.set(nd.id, { ...nd, degree: nd.degree ?? 1 });
        pulseIds.push(nd.id);
        changed = true;
      }
    }

    if (delta.addedEdges?.length) {
      for (const ed of delta.addedEdges) {
        if (!ed?.source || !ed?.target) continue;
        const dup = this.graphData.edges.some(
          (e) => e.source === ed.source && e.target === ed.target && e.relation === ed.relation
        );
        if (!dup) {
          this.graphData.edges.push(ed);
          pulseIds.push(ed.source, ed.target);
          changed = true;
        }
      }
    }

    if (!changed) return;
    this.graphData = {
      ...this.graphData,
      nodes: Array.from(byId.values()),
      node_count: byId.size,
      edge_count: this.graphData.edges.length,
    };

    // Preservar posiciones previas para nodos que ya existían
    const prevPositions = new Map(this.layout.nodes.map((n) => [n.id, [n.x, n.y, n.z] as [number, number, number]]));
    this.rebuildSceneGeometry(false, prevPositions);
    if (pulseIds.length) {
      this.triggerActivityPulse("update", pulseIds.slice(0, 6));
    }
  }

  /** Dispara pulsos luminosos visibles hacia nodos reales afectados por un evento verificable */
  triggerActivityPulse(
    kind: "search" | "create" | "link" | "validate" | "contradiction" | "update" | "session",
    nodeIds: string[]
  ): void {
    const colorMap: Record<string, string> = {
      search: NEXUS_PALETTE.physics,
      create: NEXUS_PALETTE.primaryEnergy,
      link: NEXUS_PALETTE.secondaryFilaments,
      validate: NEXUS_PALETTE.validation,
      contradiction: NEXUS_PALETTE.contradiction,
      update: NEXUS_PALETTE.seraphCore,
      session: NEXUS_PALETTE.academic,
    };
    const col = new THREE.Color(colorMap[kind] || NEXUS_PALETTE.primaryEnergy);
    this.eyeUniforms.uPulse.value = 1.0;
    if (kind === "contradiction") this.eyeUniforms.uAlert.value = 1.0;

    const origin = new THREE.Vector3(0, 0, 0);
    for (const id of nodeIds) {
      const nd = this.nodeById.get(id);
      if (!nd) continue;
      const to = new THREE.Vector3(nd.x, nd.y, nd.z);
      const mid = origin.clone().lerp(to, 0.5);
      mid.y += 3.5;
      this.activePulses.push({
        from: origin.clone(),
        via: mid,
        to,
        color: col,
        t: 0,
        speed: 0.72 + Math.random() * 0.25,
      });
    }
    if (this.activePulses.length > 44) {
      this.activePulses = this.activePulses.slice(-44);
    }
    this.dirtyFrame = true;
  }

  focusNode(id: string): boolean {
    const nd = this.nodeById.get(id);
    if (!nd) return false;
    this.selectedId = id;
    this.rebuildHighlightEdges();
    const target = new THREE.Vector3(nd.x, nd.y, nd.z);
    const dir = this.camera.position.clone().sub(this.controls.target);
    if (dir.lengthSq() < 1) dir.set(0, 4, 14);
    dir.normalize().multiplyScalar(14.5);
    this.startCameraTween(target.clone().add(dir), target);
    this.triggerActivityPulse("search", [id]);
    return true;
  }

  focusDomain(domain: string): boolean {
    const macro = resolveMacroDomain(domain);
    const anchor = this.layout.clusters.find((c) => c.key === domain || c.key === macro);
    if (!anchor) return false;
    const target = new THREE.Vector3(anchor.x, anchor.y, anchor.z);
    const offset = target.clone().normalize().multiplyScalar(22);
    if (offset.lengthSq() < 1) offset.set(0, 8, 22);
    offset.y += 6;
    this.startCameraTween(target.clone().add(offset), target);
    return true;
  }

  resetCamera(): void {
    const defaults: Record<ArchiveViewMode, [THREE.Vector3, THREE.Vector3]> = {
      ophanim: [new THREE.Vector3(0, 16, 58), new THREE.Vector3(0, 0, 0)],
      "neural-brain": [new THREE.Vector3(0, 10, 48), new THREE.Vector3(0, 0, 0)],
      "knowledge-universe": [new THREE.Vector3(0, 28, 68), new THREE.Vector3(0, 0, 0)],
      "research-tree": [new THREE.Vector3(0, 1, 46), new THREE.Vector3(0, -1, 0)],
      "competency-tree": [new THREE.Vector3(0, 3, 40), new THREE.Vector3(0, 1.5, 0)],
      timeline: [new THREE.Vector3(0, 10, 56), new THREE.Vector3(0, 0, 0)],
    };
    const [pos, tgt] = defaults[this.mode] ?? defaults.ophanim;
    this.startCameraTween(pos, tgt);
  }

  zoomStep(factor: number): void {
    const offset = this.camera.position.clone().sub(this.controls.target);
    const next = Math.max(7, Math.min(155, offset.length() * factor));
    offset.setLength(next);
    this.camera.position.copy(this.controls.target).add(offset);
    this.controls.update();
    this.dirtyFrame = true;
  }

  private startCameraTween(toPos: THREE.Vector3, toTarget: THREE.Vector3): void {
    if (this.reducedMotion) {
      this.camera.position.copy(toPos);
      this.controls.target.copy(toTarget);
      this.controls.update();
      this.dirtyFrame = true;
      return;
    }
    this.camTween = {
      active: true,
      t: 0,
      duration: 0.65,
      fromPos: this.camera.position.clone(),
      toPos: toPos.clone(),
      fromTarget: this.controls.target.clone(),
      toTarget: toTarget.clone(),
    };
    this.dirtyFrame = true;
  }

  getPerfMetrics(): ScenePerfMetrics {
    return {
      fps: Math.round(this.currentFps),
      renderedNodes: this.layout.nodes.length,
      totalNodes: this.layout.totalBeforeCap,
      truncated: this.layout.truncated,
      edgeCount: this.layout.edges.length,
      drawCalls: this.renderer.info.render.calls,
      quality: this.quality,
      paused: !this.running,
    };
  }

  getClusters(): ClusterAnchor[] {
    return this.layout.clusters;
  }

  private disposeGroupChildren(group: THREE.Group): void {
    while (group.children.length > 0) {
      const obj = group.children[0];
      group.remove(obj);
      const anyObj = obj as { geometry?: THREE.BufferGeometry; material?: THREE.Material | THREE.Material[] };
      anyObj.geometry?.dispose();
      if (Array.isArray(anyObj.material)) {
        anyObj.material.forEach((m) => m.dispose());
      } else {
        anyObj.material?.dispose();
      }
    }
    this.nodeInstMesh = null;
    this.haloInstMesh = null;
    this.contraInstMesh = null;
    this.filamentLines = null;
    this.dendriteLines = null;
    this.highlightLines = null;
  }

  private rebuildSceneGeometry(
    _modeChanged: boolean,
    preservePos?: Map<string, [number, number, number]>
  ): void {
    this.disposeGroupChildren(this.knowledgeGroup);

    // Visibilidad arquitectónica del ojo central y anillos según el modo
    const showMonumentalOphanim = this.mode === "ophanim";
    const showSubtleCore = this.mode === "knowledge-universe" || this.mode === "neural-brain";
    this.eyeGroup.visible = showMonumentalOphanim || showSubtleCore;
    this.eyeGroup.scale.setScalar(showMonumentalOphanim ? 1.0 : 0.45);
    this.ringsGroup.visible = showMonumentalOphanim;

    this.layout = computeLayout3D({
      mode: this.mode,
      graph: this.graphData,
      research: this.researchData,
      competencies: this.competencyData,
      timeline: this.timelineData,
      domainFilter: this.domainFilter,
      stateFilter: this.stateFilter,
      selectedId: this.selectedId,
      neighborsOnly: this.neighborsOnly,
      maxNodes: this.maxNodes,
    });

    if (preservePos) {
      for (const nd of this.layout.nodes) {
        const prev = preservePos.get(nd.id);
        if (prev) {
          nd.x = prev[0];
          nd.y = prev[1];
          nd.z = prev[2];
        }
      }
    }

    this.nodeById.clear();
    this.nodeIndexById.clear();
    this.layout.nodes.forEach((nd, i) => {
      this.nodeById.set(nd.id, nd);
      this.nodeIndexById.set(nd.id, i);
    });

    const nCount = this.layout.nodes.length;
    if (nCount > 0) {
      const segs = this.quality === "eco" || nCount > 3000 ? 8 : this.quality === "balanced" ? 14 : 20;
      const sphereGeo = new THREE.SphereGeometry(1, segs, Math.max(6, Math.floor(segs * 0.75)));
      const nodeMat = new THREE.MeshStandardMaterial({
        color: 0xffffff,
        roughness: 0.34,
        metalness: 0.18,
        emissive: new THREE.Color(0x1b1236),
        emissiveIntensity: 0.55,
      });

      this.nodeInstMesh = new THREE.InstancedMesh(sphereGeo, nodeMat, nCount);
      const dummy = new THREE.Object3D();
      const col = new THREE.Color();

      for (let i = 0; i < nCount; i++) {
        const nd = this.layout.nodes[i];
        dummy.position.set(nd.x, nd.y, nd.z);
        dummy.scale.setScalar(nd.radius);
        dummy.updateMatrix();
        this.nodeInstMesh.setMatrixAt(i, dummy.matrix);
        col.set(nd.color);
        this.nodeInstMesh.setColorAt(i, col);
      }
      this.nodeInstMesh.instanceMatrix.needsUpdate = true;
      if (this.nodeInstMesh.instanceColor) this.nodeInstMesh.instanceColor.needsUpdate = true;
      this.knowledgeGroup.add(this.nodeInstMesh);

      // Halos suaves aditivos para hubs, nodos validados y resultados
      if (this.quality !== "eco") {
        const haloGeo = new THREE.SphereGeometry(1.3, 12, 10);
        const haloMat = new THREE.MeshBasicMaterial({
          color: 0xffffff,
          transparent: true,
          opacity: this.quality === "cinematic" ? 0.16 : 0.1,
          blending: THREE.AdditiveBlending,
          depthWrite: false,
        });
        this.haloInstMesh = new THREE.InstancedMesh(haloGeo, haloMat, nCount);
        for (let i = 0; i < nCount; i++) {
          const nd = this.layout.nodes[i];
          const showHalo = nd.isHub || nd.isValidated || nd.isContradiction || nCount <= 120;
          dummy.position.set(nd.x, nd.y, nd.z);
          dummy.scale.setScalar(showHalo ? nd.radius * (nd.isHub ? 1.22 : 1.05) : 0.001);
          dummy.updateMatrix();
          this.haloInstMesh.setMatrixAt(i, dummy.matrix);
          col.set(nd.isValidated ? NEXUS_PALETTE.validation : nd.color);
          this.haloInstMesh.setColorAt(i, col);
        }
        this.haloInstMesh.instanceMatrix.needsUpdate = true;
        if (this.haloInstMesh.instanceColor) this.haloInstMesh.instanceColor.needsUpdate = true;
        this.knowledgeGroup.add(this.haloInstMesh);
      }

      // Marcadores octaédricos de contradicción (#EF4444)
      const contras = this.layout.nodes.filter((n) => n.isContradiction);
      this.contraIndexToId = contras.map((c) => c.id);
      if (contras.length > 0) {
        const octGeo = new THREE.OctahedronGeometry(1.38, 0);
        const octMat = new THREE.MeshBasicMaterial({
          color: new THREE.Color(NEXUS_PALETTE.contradiction),
          wireframe: true,
          transparent: true,
          opacity: 0.85,
        });
        this.contraInstMesh = new THREE.InstancedMesh(octGeo, octMat, contras.length);
        contras.forEach((c, idx) => {
          dummy.position.set(c.x, c.y, c.z);
          dummy.scale.setScalar(c.radius);
          dummy.updateMatrix();
          this.contraInstMesh!.setMatrixAt(idx, dummy.matrix);
        });
        this.contraInstMesh.instanceMatrix.needsUpdate = true;
        this.knowledgeGroup.add(this.contraInstMesh);
      }
    }

    // Filamentos dendríticos curvos
    if (this.layout.dendrites.length > 0) {
      const steps = this.quality === "eco" ? 6 : 12;
      const pts: number[] = [];
      const cols: number[] = [];
      const tmpC = new THREE.Color();
      const coreC = new THREE.Color(NEXUS_PALETTE.primaryEnergy);

      for (const d of this.layout.dendrites) {
        const curve = new THREE.QuadraticBezierCurve3(
          new THREE.Vector3(...d.from),
          new THREE.Vector3(...d.via),
          new THREE.Vector3(...d.to)
        );
        const sampled = curve.getPoints(steps);
        tmpC.set(d.color);
        for (let i = 0; i < sampled.length - 1; i++) {
          const p0 = sampled[i];
          const p1 = sampled[i + 1];
          pts.push(p0.x, p0.y, p0.z, p1.x, p1.y, p1.z);
          const frac = i / steps;
          const cA = coreC.clone().lerp(tmpC, frac);
          const cB = coreC.clone().lerp(tmpC, frac + 1 / steps);
          cols.push(cA.r, cA.g, cA.b, cB.r, cB.g, cB.b);
        }
      }
      const dGeo = new THREE.BufferGeometry();
      dGeo.setAttribute("position", new THREE.Float32BufferAttribute(pts, 3));
      dGeo.setAttribute("color", new THREE.Float32BufferAttribute(cols, 3));
      const dMat = new THREE.LineBasicMaterial({
        vertexColors: true,
        transparent: true,
        opacity: this.quality === "cinematic" ? 0.62 : 0.48,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      });
      this.dendriteLines = new THREE.LineSegments(dGeo, dMat);
      this.knowledgeGroup.add(this.dendriteLines);
    }

    // Anclajes estructurales huecos para dominios vacíos ("Pendiente de desarrollo", cero nodos documentales falsos)
    const emptyAnchors = this.layout.clusters.filter((c) => c.pendingDevelopment);
    if (emptyAnchors.length > 0 && this.mode === "ophanim") {
      const wireGeo = new THREE.OctahedronGeometry(1.15, 0);
      for (const ea of emptyAnchors) {
        const wireMat = new THREE.MeshBasicMaterial({
          color: new THREE.Color(ea.color),
          wireframe: true,
          transparent: true,
          opacity: 0.42,
        });
        const mesh = new THREE.Mesh(wireGeo, wireMat);
        mesh.position.set(ea.x, ea.y, ea.z);
        this.knowledgeGroup.add(mesh);
      }
    }

    // Filamentos semánticos curvos Bézier 3D
    const maxEdges = this.quality === "eco" ? 1500 : this.quality === "balanced" ? 4500 : 9000;
    const drawEdges = this.layout.edges.slice(0, maxEdges);
    if (drawEdges.length > 0) {
      const steps = drawEdges.length > 1500 || this.quality === "eco" ? 4 : 9;
      const pts: number[] = [];
      const cols: number[] = [];
      const tmpC = new THREE.Color();

      for (const e of drawEdges) {
        const s = this.nodeById.get(e.source);
        const t = this.nodeById.get(e.target);
        if (!s || !t) continue;
        const pS = new THREE.Vector3(s.x, s.y, s.z);
        const pT = new THREE.Vector3(t.x, t.y, t.z);
        const mid = pS.clone().add(pT).multiplyScalar(0.5);
        // Curvatura suave alejándose ligeramente del centro para evitar saturación plana
        const arch = mid.clone().normalize().multiplyScalar(Math.min(4.2, pS.distanceTo(pT) * 0.16));
        mid.add(arch);

        const curve = new THREE.QuadraticBezierCurve3(pS, mid, pT);
        const sampled = curve.getPoints(steps);
        tmpC.set(e.color);
        const intensity = e.aiProposed ? 0.55 : 0.92;
        for (let i = 0; i < sampled.length - 1; i++) {
          const p0 = sampled[i];
          const p1 = sampled[i + 1];
          pts.push(p0.x, p0.y, p0.z, p1.x, p1.y, p1.z);
          cols.push(
            tmpC.r * intensity,
            tmpC.g * intensity,
            tmpC.b * intensity,
            tmpC.r * intensity,
            tmpC.g * intensity,
            tmpC.b * intensity
          );
        }
      }

      const eGeo = new THREE.BufferGeometry();
      eGeo.setAttribute("position", new THREE.Float32BufferAttribute(pts, 3));
      eGeo.setAttribute("color", new THREE.Float32BufferAttribute(cols, 3));
      const eMat = new THREE.LineBasicMaterial({
        vertexColors: true,
        transparent: true,
        opacity: drawEdges.length > 800 ? 0.2 : 0.42,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      });
      this.filamentLines = new THREE.LineSegments(eGeo, eMat);
      this.knowledgeGroup.add(this.filamentLines);
    }

    this.rebuildHighlightEdges();
    this.dirtyFrame = true;
  }

  private updateNodeColors(): void {
    if (!this.nodeInstMesh) return;
    const active = this.selectedId || this.hoveredId;
    const neighbors = new Set<string>();
    if (active) {
      neighbors.add(active);
      for (const e of this.layout.edges) {
        if (e.source === active) neighbors.add(e.target);
        if (e.target === active) neighbors.add(e.source);
      }
    }
    const col = new THREE.Color();
    const dimBase = new THREE.Color(0x28304a);

    for (let i = 0; i < this.layout.nodes.length; i++) {
      const nd = this.layout.nodes[i];
      col.set(nd.color);
      if (this.searchHitIds.has(nd.id)) {
        col.lerp(new THREE.Color(0xffffff), 0.42);
      } else if (nd.id === this.selectedId) {
        col.set(0xffffff);
      } else if (active && !neighbors.has(nd.id)) {
        col.lerp(dimBase, 0.72);
      }
      this.nodeInstMesh.setColorAt(i, col);
    }
    if (this.nodeInstMesh.instanceColor) this.nodeInstMesh.instanceColor.needsUpdate = true;
  }

  private rebuildHighlightEdges(): void {
    if (this.highlightLines) {
      this.knowledgeGroup.remove(this.highlightLines);
      this.highlightLines.geometry.dispose();
      (this.highlightLines.material as THREE.Material).dispose();
      this.highlightLines = null;
    }
    this.updateNodeColors();

    const active = this.selectedId || this.hoveredId;
    if (!active) return;

    const pts: number[] = [];
    const cols: number[] = [];
    const cBright = new THREE.Color(NEXUS_PALETTE.seraphCore);
    const cWarn = new THREE.Color(NEXUS_PALETTE.research);

    for (const e of this.layout.edges) {
      if (e.source !== active && e.target !== active) continue;
      const s = this.nodeById.get(e.source);
      const t = this.nodeById.get(e.target);
      if (!s || !t) continue;
      const pS = new THREE.Vector3(s.x, s.y, s.z);
      const pT = new THREE.Vector3(t.x, t.y, t.z);
      const mid = pS.clone().add(pT).multiplyScalar(0.5);
      mid.add(mid.clone().normalize().multiplyScalar(Math.min(4.2, pS.distanceTo(pT) * 0.16)));
      const sampled = new THREE.QuadraticBezierCurve3(pS, mid, pT).getPoints(14);
      const col = e.relation === "contradicts" ? new THREE.Color(NEXUS_PALETTE.contradiction) : e.aiProposed ? cWarn : cBright;
      for (let i = 0; i < sampled.length - 1; i++) {
        pts.push(sampled[i].x, sampled[i].y, sampled[i].z, sampled[i + 1].x, sampled[i + 1].y, sampled[i + 1].z);
        cols.push(col.r, col.g, col.b, col.r, col.g, col.b);
      }
    }

    if (pts.length > 0) {
      const geo = new THREE.BufferGeometry();
      geo.setAttribute("position", new THREE.Float32BufferAttribute(pts, 3));
      geo.setAttribute("color", new THREE.Float32BufferAttribute(cols, 3));
      const mat = new THREE.LineBasicMaterial({
        vertexColors: true,
        transparent: true,
        opacity: 0.95,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      });
      this.highlightLines = new THREE.LineSegments(geo, mat);
      this.knowledgeGroup.add(this.highlightLines);
    }
  }

  private updateScreenLabels(): void {
    if (!this.showLabels) {
      for (const el of this.labelPool) el.style.display = "none";
      return;
    }

    const w = this.renderer.domElement.clientWidth;
    const h = this.renderer.domElement.clientHeight;
    if (w < 40 || h < 40) return;

    const maxLabels = this.quality === "cinematic" ? 42 : this.quality === "balanced" ? 26 : 16;
    const candidates: Array<{ nd: Node3DRecord; sx: number; sy: number; dist: number; score: number }> = [];
    const proj = new THREE.Vector3();
    const camPos = this.camera.position;

    for (const nd of this.layout.nodes) {
      proj.set(nd.x, nd.y + nd.radius + 0.45, nd.z);
      const dist = proj.distanceTo(camPos);
      proj.project(this.camera);
      if (proj.z < -1 || proj.z > 1) continue;
      const sx = (proj.x * 0.5 + 0.5) * w;
      const sy = (-proj.y * 0.5 + 0.5) * h;
      if (sx < 24 || sx > w - 24 || sy < 48 || sy > h - 42) continue;

      let score = nd.priority - dist * 0.65;
      if (nd.id === this.selectedId) score += 1000;
      else if (nd.id === this.hoveredId) score += 800;
      else if (this.searchHitIds.has(nd.id)) score += 450;
      candidates.push({ nd, sx, sy, dist, score });
    }

    candidates.sort((a, b) => b.score - a.score);

    // Anti-colisión en espacio pantalla (cajas delimitadoras AABB)
    const placedBoxes: Array<[number, number, number, number]> = [];
    let used = 0;

    for (const c of candidates) {
      if (used >= maxLabels) break;
      const txt = c.nd.title.length > 26 ? `${c.nd.title.slice(0, 24)}…` : c.nd.title;
      const boxW = Math.min(185, txt.length * 6.5 + 18);
      const boxH = 20;
      const x0 = c.sx - boxW / 2;
      const y0 = c.sy - boxH / 2;
      const x1 = x0 + boxW;
      const y1 = y0 + boxH;

      let overlaps = false;
      for (const b of placedBoxes) {
        if (x0 < b[2] + 6 && x1 > b[0] - 6 && y0 < b[3] + 4 && y1 > b[1] - 4) {
          overlaps = true;
          break;
        }
      }
      if (overlaps && c.nd.id !== this.selectedId && c.nd.id !== this.hoveredId) continue;

      placedBoxes.push([x0, y0, x1, y1]);
      let el = this.labelPool[used];
      if (!el) {
        el = document.createElement("div");
        el.className = "seraph-3d-label";
        this.labelLayer.appendChild(el);
        this.labelPool.push(el);
      }
      el.style.display = "block";
      el.style.transform = `translate3d(${Math.round(c.sx)}px, ${Math.round(c.sy)}px, 0) translate(-50%, -100%)`;
      el.textContent =
        this.mode === "research-tree" || this.mode === "competency-tree"
          ? `${c.nd.statusSymbol} ${txt}`
          : txt;
      el.classList.toggle("selected", c.nd.id === this.selectedId || c.nd.id === this.hoveredId);
      el.classList.toggle("contradiction", c.nd.isContradiction);
      el.style.borderColor = c.nd.id === this.selectedId ? "#E9D5FF" : `${c.nd.color}66`;
      used++;
    }

    for (let i = used; i < this.labelPool.length; i++) {
      this.labelPool[i].style.display = "none";
    }
  }

  private updatePulses(dt: number): void {
    if (!this.pulseMesh) return;
    if (!this.activePulses.length) {
      this.pulseMesh.count = 0;
      return;
    }
    const dummy = new THREE.Object3D();
    const alive: ActivePulse[] = [];

    for (const p of this.activePulses) {
      p.t += dt * p.speed;
      if (p.t >= 1) continue;
      const inv = 1 - p.t;
      const x = inv * inv * p.from.x + 2 * inv * p.t * p.via.x + p.t * p.t * p.to.x;
      const y = inv * inv * p.from.y + 2 * inv * p.t * p.via.y + p.t * p.t * p.to.y;
      const z = inv * inv * p.from.z + 2 * inv * p.t * p.via.z + p.t * p.t * p.to.z;

      dummy.position.set(x, y, z);
      dummy.scale.setScalar(0.85 + Math.sin(p.t * Math.PI) * 0.65);
      dummy.updateMatrix();
      this.pulseMesh.setMatrixAt(alive.length, dummy.matrix);
      this.pulseMesh.setColorAt(alive.length, p.color);
      alive.push(p);
    }

    this.activePulses = alive;
    this.pulseMesh.count = alive.length;
    this.pulseMesh.instanceMatrix.needsUpdate = true;
    if (this.pulseMesh.instanceColor) this.pulseMesh.instanceColor.needsUpdate = true;
    this.dirtyFrame = true;
  }

  private handleResize(): void {
    const rect = this.host.getBoundingClientRect();
    const w = Math.floor(rect.width);
    const h = Math.floor(rect.height);
    if (w < 20 || h < 20) {
      this.pause();
      return;
    }
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h, false);
    this.dirtyFrame = true;
    if (!this.running && !document.hidden) this.start();
  }

  start(): void {
    if (this.running || document.hidden) return;
    this.running = true;
    this.lastFrameMs = performance.now();
    this.dirtyFrame = true;
    const loop = (now: number) => {
      if (!this.running) return;
      const dt = Math.min(0.05, Math.max(0.001, (now - this.lastFrameMs) / 1000));
      this.lastFrameMs = now;
      this.tick(dt);
      this.rafId = window.requestAnimationFrame(loop);
    };
    this.rafId = window.requestAnimationFrame(loop);
  }

  pause(): void {
    this.running = false;
    if (this.rafId !== null) {
      window.cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
  }

  private tick(dt: number): void {
    this.elapsed += dt;

    // Transición suave de cámara
    if (this.camTween.active) {
      this.camTween.t = Math.min(1, this.camTween.t + dt / this.camTween.duration);
      const ease = 1 - Math.pow(1 - this.camTween.t, 3);
      this.camera.position.lerpVectors(this.camTween.fromPos, this.camTween.toPos, ease);
      this.controls.target.lerpVectors(this.camTween.fromTarget, this.camTween.toTarget, ease);
      if (this.camTween.t >= 1) this.camTween.active = false;
      this.dirtyFrame = true;
    }

    this.controls.update();

    // Animaciones suaves del núcleo Ophanim y anillos (respetando reducedMotion y Eco)
    if (!this.reducedMotion) {
      this.eyeUniforms.uTime.value = this.elapsed;
      this.eyeUniforms.uPulse.value = Math.max(0, this.eyeUniforms.uPulse.value - dt * 0.65);
      this.eyeUniforms.uAlert.value = Math.max(0, this.eyeUniforms.uAlert.value - dt * 0.35);

      if (this.ringsGroup.visible && this.quality !== "eco") {
        this.ringMeshes.forEach((rm, i) => {
          rm.rotation.z += dt * (i % 2 === 0 ? 0.055 : -0.042);
        });
        this.dirtyFrame = true;
      }
      if (this.eyeGroup.visible) {
        // El ojo observa suavemente hacia la cámara
        this.eyeMesh.lookAt(this.camera.position);
        if (this.quality !== "eco") this.dirtyFrame = true;
      }
      if (this.dustPoints && this.quality === "cinematic") {
        this.dustPoints.rotation.y += dt * 0.008;
      }
    }

    this.updatePulses(dt);

    if (this.dirtyFrame || this.quality !== "eco") {
      this.renderer.render(this.scene, this.camera);
      this.updateScreenLabels();
      this.dirtyFrame = false;

      this.fpsAccum += dt;
      this.fpsFrames++;
      if (this.fpsAccum >= 0.75) {
        this.currentFps = this.fpsFrames / this.fpsAccum;
        this.fpsAccum = 0;
        this.fpsFrames = 0;
        this.callbacks.onMetrics?.(this.getPerfMetrics());
      }
    }
  }

  dispose(): void {
    this.pause();
    document.removeEventListener("visibilitychange", this.onVisChangeBound);
    this.resizeObserver?.disconnect();
    this.controls.dispose();
    this.disposeGroupChildren(this.knowledgeGroup);
    this.disposeGroupChildren(this.eyeGroup);
    this.disposeGroupChildren(this.ringsGroup);
    this.disposeGroupChildren(this.pulseGroup);
    if (this.dustPoints) {
      this.dustPoints.geometry.dispose();
      (this.dustPoints.material as THREE.Material).dispose();
    }
    this.renderer.dispose();
    this.renderer.domElement.remove();
    this.labelLayer.remove();
  }
}
