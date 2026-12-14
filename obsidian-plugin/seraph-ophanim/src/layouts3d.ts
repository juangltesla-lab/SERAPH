/**
 * Motor determinista de layouts espaciales 3D para los 6 modos de SERAPH Ophanim Cognitive Nexus.
 * Diseñado para escalar desde bóvedas pequeñas (30–80 notas reales) hasta 10.000+ nodos en O(N).
 */
import {
  ArchiveEdge,
  ArchiveNode,
  ArchiveViewMode,
  CompetencyTreeData,
  DOMAIN_META,
  EPISTEMIC_OUTCOME_VISUALS,
  GraphSnapshot,
  MACRO_DOMAIN_LIST,
  MACRO_DOMAIN_META,
  NEXUS_PALETTE,
  ResearchTreeData,
  resolveMacroDomain,
  STATUS_VISUALS,
  TimelineItem,
} from "./types";

export interface Node3DRecord {
  id: string;
  title: string;
  rel_path: string;
  domain: string;
  entity_type: string;
  status: string;
  color: string;
  statusColor: string;
  statusSymbol: string;
  x: number;
  y: number;
  z: number;
  radius: number;
  priority: number;
  isHub: boolean;
  isContradiction: boolean;
  isValidated: boolean;
  sublabel: string;
  raw: unknown;
}

export interface Edge3DRecord {
  source: string;
  target: string;
  relation: string;
  aiProposed: boolean;
  verified: boolean;
  color: string;
  kind: "semantic" | "dependency";
}

export interface DendriteFilament {
  from: [number, number, number];
  via: [number, number, number];
  to: [number, number, number];
  color: string;
  opacity: number;
  crossDomain?: boolean;
}

export interface ClusterAnchor {
  key: string;
  label: string;
  color: string;
  x: number;
  y: number;
  z: number;
  count: number;
  pendingDevelopment?: boolean;
}

export interface Layout3DResult {
  nodes: Node3DRecord[];
  edges: Edge3DRecord[];
  dendrites: DendriteFilament[];
  clusters: ClusterAnchor[];
  totalBeforeCap: number;
  truncated: boolean;
}

function hash32(s: string): number {
  let h = 2166136261;
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}

function unitRand(seed: string, salt = 0): number {
  const h = hash32(`${seed}#${salt}`);
  return (h % 100000) / 100000;
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function relationColor(relation: string, aiProposed: boolean): string {
  if (relation === "contradicts") return NEXUS_PALETTE.contradiction;
  if (relation === "supports") return NEXUS_PALETTE.validation;
  if (aiProposed) return NEXUS_PALETTE.research;
  if (relation === "depends_on" || relation === "requires" || relation === "derives_from") {
    return NEXUS_PALETTE.primaryEnergy;
  }
  return NEXUS_PALETTE.secondaryFilaments;
}

function selectGraphSubset(
  snap: GraphSnapshot,
  domainFilter: string,
  stateFilter: string,
  selectedId: string | null,
  neighborsOnly: boolean,
  maxNodes: number
): { nodes: ArchiveNode[]; total: number; truncated: boolean } {
  let pool = snap.nodes;
  if (domainFilter && domainFilter !== "all") {
    const df = domainFilter.toLowerCase();
    const dfMacro = resolveMacroDomain(df);
    pool = pool.filter((n) => {
      const mDom = n.macro_domain || resolveMacroDomain(n.domain);
      const sec = n.secondary_domains ?? [];
      const secM = n.secondary_macro_domains ?? sec.map((s) => resolveMacroDomain(s));
      return (
        n.domain === df ||
        mDom === df ||
        mDom === dfMacro ||
        sec.includes(df) ||
        secM.includes(df) ||
        secM.includes(dfMacro)
      );
    });
  }
  if (stateFilter && stateFilter !== "all") {
    const sf = stateFilter.toLowerCase();
    pool = pool.filter(
      (n) =>
        (n.status || "").toLowerCase() === sf ||
        (n.learning_state || "").toLowerCase() === sf ||
        (n.project_state || "").toLowerCase() === sf ||
        (n.hypothesis_state || "").toLowerCase() === sf
    );
  }
  if (neighborsOnly && selectedId) {
    const allow = new Set<string>([selectedId]);
    for (const e of snap.edges) {
      if (e.source === selectedId) allow.add(e.target);
      if (e.target === selectedId) allow.add(e.source);
    }
    const sub = pool.filter((n) => allow.has(n.id));
    if (sub.length > 0) pool = sub;
  }

  const total = pool.length;
  if (total <= maxNodes) {
    return { nodes: pool, total, truncated: false };
  }

  // LOD inteligente: prioriza seleccionado, hubs, investigaciones, contradicciones y grado
  const ranked = [...pool].sort((a, b) => {
    if (a.id === selectedId) return -1;
    if (b.id === selectedId) return 1;
    const score = (n: ArchiveNode) =>
      (n.degree || 0) * 4 +
      (n.entity_type === "research-project" || n.entity_type === "project" ? 30 : 0) +
      (n.entity_type === "contradiction" ? 25 : 0) +
      (n.entity_type === "milestone" ? 12 : 0);
    return score(b) - score(a);
  });
  return { nodes: ranked.slice(0, maxNodes), total, truncated: true };
}

/** Posición de estación orbital sobre los 3 anillos del Ophanim para cada uno de los 12 macro-dominios */
export function domainOrbitalStation(domain: string): [number, number, number] {
  const macroId = MACRO_DOMAIN_META[domain] ? domain : resolveMacroDomain(domain);
  const meta = MACRO_DOMAIN_META[macroId] ?? MACRO_DOMAIN_META["library-memory"];
  const ringRadii = [11.0, 14.4, 17.8];
  const r = ringRadii[meta.ringIndex] ?? 14.4;
  const az = (meta.angleDeg * Math.PI) / 180;
  const el = meta.elevation;
  return [
    Math.cos(az) * Math.cos(el) * r,
    Math.sin(el) * r * 0.9,
    Math.sin(az) * Math.cos(el) * r,
  ];
}

export function computeLayout3D(params: {
  mode: ArchiveViewMode;
  graph: GraphSnapshot | null;
  research: ResearchTreeData | null;
  competencies: CompetencyTreeData | null;
  timeline: TimelineItem[];
  domainFilter: string;
  stateFilter?: string;
  selectedId: string | null;
  neighborsOnly: boolean;
  maxNodes: number;
}): Layout3DResult {
  const { mode, graph, research, competencies, timeline, domainFilter, stateFilter = "all", selectedId, neighborsOnly, maxNodes } = params;

  if (mode === "research-tree") {
    return buildResearchTree3D(research);
  }
  if (mode === "competency-tree") {
    return buildCompetencyTree3D(competencies, domainFilter);
  }
  if (mode === "timeline") {
    return buildTimeline3D(timeline, domainFilter, maxNodes);
  }

  if (!graph || !graph.nodes.length) {
    return { nodes: [], edges: [], dendrites: [], clusters: [], totalBeforeCap: 0, truncated: false };
  }

  const { nodes: subset, total, truncated } = selectGraphSubset(
    graph,
    domainFilter,
    stateFilter,
    selectedId,
    neighborsOnly,
    maxNodes
  );
  const visibleIds = new Set(subset.map((n) => n.id));
  const edges: Edge3DRecord[] = graph.edges
    .filter((e) => visibleIds.has(e.source) && visibleIds.has(e.target))
    .map((e) => {
      const ai = Boolean(e.ai_proposed);
      return {
        source: e.source,
        target: e.target,
        relation: e.relation,
        aiProposed: ai,
        verified: e.verified !== false && !ai,
        color: relationColor(e.relation, ai),
        kind: e.relation === "depends_on" || e.relation === "requires" ? "dependency" : "semantic",
      };
    });

  if (mode === "neural-brain") {
    return buildNeuralBrain3D(subset, edges, total, truncated);
  }
  if (mode === "knowledge-universe") {
    return buildKnowledgeUniverse3D(subset, edges, total, truncated);
  }
  return buildOphanimNexus3D(subset, edges, total, truncated, domainFilter === "all" && stateFilter === "all");
}

/**
 * MODO 1 — OPHANIM COGNITIVE NEXUS
 * Ojo central (0,0,0) -> 3 Anillos orbitales -> 12 Macro-Dominios -> Dendritas neuronales -> Filamentos interdisciplinarios
 */
function buildOphanimNexus3D(
  subset: ArchiveNode[],
  edges: Edge3DRecord[],
  totalBeforeCap: number,
  truncated: boolean,
  includeEmptyAnchors = true
): Layout3DResult {
  const nodes: Node3DRecord[] = [];
  const dendrites: DendriteFilament[] = [];
  const clusters: ClusterAnchor[] = [];

  // Agrupar por los 12 macro-dominios cognitivos (Sección 24)
  const byDomain = new Map<string, ArchiveNode[]>();
  for (const n of subset) {
    const dom = n.macro_domain && MACRO_DOMAIN_META[n.macro_domain] ? n.macro_domain : resolveMacroDomain(n.domain);
    const arr = byDomain.get(dom) ?? [];
    arr.push(n);
    byDomain.set(dom, arr);
  }

  const spreadScale = subset.length > 500 ? 1.55 : subset.length > 150 ? 1.25 : 1.0;
  let crossFilamentCount = 0;

  for (const [dom, list] of byDomain.entries()) {
    const meta = MACRO_DOMAIN_META[dom] ?? MACRO_DOMAIN_META["library-memory"];
    const station = domainOrbitalStation(dom);
    const sx = station[0];
    const sy = station[1];
    const sz = station[2];
    const sLen = Math.hypot(sx, sy, sz) || 1;
    const rx = sx / sLen;
    const ry = sy / sLen;
    const rz = sz / sLen;
    const ux = -rz;
    const uy = 0;
    const uz = rx;
    const uLen = Math.hypot(ux, uy, uz) || 1;
    const tx = ux / uLen;
    const ty = uy / uLen;
    const tz = uz / uLen;
    const bx = ry * tz - rz * ty;
    const by = rz * tx - rx * tz;
    const bz = rx * ty - ry * tx;

    const trunkDist = (8.2 + Math.min(8, Math.sqrt(list.length) * 1.15)) * spreadScale;
    const cx = sx + rx * trunkDist;
    const cy = sy + ry * trunkDist * 0.85;
    const cz = sz + rz * trunkDist;

    clusters.push({
      key: dom,
      label: meta.shortLabel,
      color: meta.color,
      x: cx,
      y: cy,
      z: cz,
      count: list.length,
      pendingDevelopment: false,
    });

    dendrites.push({
      from: [sx, sy, sz],
      via: [
        (sx + cx) * 0.5 + bx * 1.4,
        (sy + cy) * 0.5 + by * 1.4 + 0.9,
        (sz + cz) * 0.5 + bz * 1.4,
      ],
      to: [cx, cy, cz],
      color: meta.color,
      opacity: 0.52,
    });

    const sorted = [...list].sort((a, b) => {
      const wA =
        (a.entity_type === "research-project" || a.entity_type === "project" || a.entity_type === "knowledge-domain" ? 50 : 0) +
        (a.degree || 0) * 3;
      const wB =
        (b.entity_type === "research-project" || b.entity_type === "project" || b.entity_type === "knowledge-domain" ? 50 : 0) +
        (b.degree || 0) * 3;
      return wB - wA || a.id.localeCompare(b.id);
    });

    const goldenAngle = 2.399963229728653;
    const nCount = sorted.length;
    sorted.forEach((n, idx) => {
      const isProjectHub =
        n.entity_type === "research-project" ||
        n.entity_type === "project" ||
        n.entity_type === "knowledge-domain";
      const isContra =
        n.entity_type === "contradiction" ||
        n.epistemic_outcome === "invalidated" ||
        n.epistemic_outcome === "insufficient-justification";
      const isVal =
        (Boolean(n.validated) && (n.status === "validated" || n.status === "demonstrated-competency")) ||
        n.epistemic_outcome === "preserved-independent-basis";
      const effStatus = (n.project_state || n.learning_state || n.status || "pending").toLowerCase();
      const stVis = STATUS_VISUALS[effStatus] ?? STATUS_VISUALS[(n.status || "").toLowerCase()] ?? STATUS_VISUALS.pending;
      const epVis = n.epistemic_outcome ? EPISTEMIC_OUTCOME_VISUALS[n.epistemic_outcome] : undefined;
      const nodeColor = isContra
        ? NEXUS_PALETTE.contradiction
        : n.epistemic_outcome === "pending-review" || n.epistemic_outcome === "preserved-independent-basis" || n.epistemic_outcome === "reformulated"
        ? epVis?.color ?? meta.color
        : DOMAIN_META[n.domain]?.color ?? meta.color;

      let px: number;
      let py: number;
      let pz: number;

      if (idx === 0 && (isProjectHub || nCount > 2)) {
        px = cx;
        py = cy;
        pz = cz;
      } else {
        const frac = (idx + 0.6) / Math.max(1, nCount);
        const branchDepth = (2.6 + Math.pow(frac, 0.72) * (6.8 + Math.min(12, Math.sqrt(nCount) * 1.4))) * spreadScale;
        const theta = idx * goldenAngle + unitRand(n.id, 1) * 0.25;
        const coneR = (2.2 + Math.sqrt(idx + 1) * 1.45) * (nCount > 250 ? 1.35 : 1.0);
        const radialLift = branchDepth * 0.58;
        const ox = Math.cos(theta) * coneR;
        const oy = Math.sin(theta) * coneR * 0.86;
        px = cx + rx * radialLift + tx * ox + bx * oy;
        py = cy + ry * radialLift + ty * ox + by * oy;
        pz = cz + rz * radialLift + tz * ox + bz * oy;

        if (idx < 28 || isProjectHub || isContra) {
          dendrites.push({
            from: [cx, cy, cz],
            via: [
              (cx + px) * 0.5 + bx * ((idx % 2 === 0 ? 1 : -1) * 0.9),
              (cy + py) * 0.5 + 0.65,
              (cz + pz) * 0.5 + tz * ((idx % 2 === 0 ? -1 : 1) * 0.8),
            ],
            to: [px, py, pz],
            color: isContra ? NEXUS_PALETTE.contradiction : nodeColor,
            opacity: nCount > 200 ? 0.2 : 0.34,
          });
        }
      }

      // Filamentos interdisciplinarios curvos hacia estaciones orbitales de dominios secundarios (sin duplicar notas)
      const secMacros =
        n.secondary_macro_domains ??
        Array.from(new Set((n.secondary_domains ?? []).map((sd) => resolveMacroDomain(sd)).filter((m) => m !== dom)));
      if (secMacros.length > 0 && crossFilamentCount < 140) {
        for (const sm of secMacros.slice(0, 3)) {
          if (sm === dom) continue;
          const [tx2, ty2, tz2] = domainOrbitalStation(sm);
          const midX = (px + tx2) * 0.5;
          const midY = (py + ty2) * 0.5 + 3.2;
          const midZ = (pz + tz2) * 0.5;
          dendrites.push({
            from: [px, py, pz],
            via: [midX * 0.72, midY, midZ * 0.72],
            to: [tx2, ty2, tz2],
            color: MACRO_DOMAIN_META[sm]?.color ?? NEXUS_PALETTE.interdisciplinaryFilament,
            opacity: 0.24,
            crossDomain: true,
          });
          crossFilamentCount++;
        }
      }

      const rad = clamp(
        0.38 + Math.sqrt(n.degree || 0) * 0.12 + (isProjectHub ? 0.36 : n.entity_type === "milestone" ? 0.08 : 0),
        0.36,
        1.08
      );
      const priority =
        (isProjectHub ? 100 : 0) +
        (isContra ? 80 : 0) +
        (n.entity_type === "milestone" ? 30 : 0) +
        (n.degree || 0) * 5;

      nodes.push({
        id: n.id,
        title: n.title,
        rel_path: n.rel_path,
        domain: dom,
        entity_type: n.entity_type,
        status: effStatus,
        color: nodeColor,
        statusColor: stVis.color,
        statusSymbol: stVis.symbol,
        x: px,
        y: py,
        z: pz,
        radius: rad,
        priority,
        isHub: isProjectHub || (n.degree || 0) >= 5,
        isContradiction: isContra,
        isValidated: isVal,
        sublabel: `${meta.shortLabel} · ${stVis.label}`,
        raw: n,
      });
    });
  }

  // Dominios vacíos aparecen únicamente como anclajes estructurales "Pendiente de desarrollo" (cero nodos ficticios)
  if (includeEmptyAnchors) {
    for (const md of MACRO_DOMAIN_LIST) {
      if (byDomain.has(md.id)) continue;
      const [sx, sy, sz] = domainOrbitalStation(md.id);
      const sLen = Math.hypot(sx, sy, sz) || 1;
      const cx = sx + (sx / sLen) * 5.2;
      const cy = sy + (sy / sLen) * 4.4;
      const cz = sz + (sz / sLen) * 5.2;
      clusters.push({
        key: md.id,
        label: `${md.shortLabel} · Pendiente de desarrollo`,
        color: md.color,
        x: cx,
        y: cy,
        z: cz,
        count: 0,
        pendingDevelopment: true,
      });
    }
  }

  return { nodes, edges, dendrites, clusters, totalBeforeCap, truncated };
}

/**
 * MODO 2 — NEURAL BRAIN
 * Restricción espacial cortical bi-hemisférica (estética visual orgánica, sin simular biología).
 */
function buildNeuralBrain3D(
  subset: ArchiveNode[],
  edges: Edge3DRecord[],
  totalBeforeCap: number,
  truncated: boolean
): Layout3DResult {
  const nodes: Node3DRecord[] = [];
  const clusters: ClusterAnchor[] = [];
  const dendrites: DendriteFilament[] = [];

  // Regiones corticales por dominio (hemisferio izq: formal/analítico; hemisferio der: investigación/proyectos/memoria)
  const regionMap: Record<string, [number, number, number]> = {
    mathematics: [-11, 5.5, 4],
    physics: [-12, 1.5, -5],
    engineering: [-9.5, -4.5, 5],
    research: [11, 5.5, 3],
    projects: [11.5, -1.5, 6],
    academic: [10, 4.5, -6],
    library: [9.5, -5.0, -5],
    "cognitive-memory": [3.5, 1.0, -10.5],
    "seraph-memory": [-3.5, 1.0, -10.5],
    system: [0, -1.5, 0],
  };

  const byDom = new Map<string, ArchiveNode[]>();
  for (const n of subset) {
    const d = DOMAIN_META[n.domain] ? n.domain : "system";
    const arr = byDom.get(d) ?? [];
    arr.push(n);
    byDom.set(d, arr);
  }

  const golden = 2.399963229728653;
  for (const [dom, list] of byDom.entries()) {
    const meta = DOMAIN_META[dom] ?? DOMAIN_META.system;
    const base = regionMap[dom] ?? [0, 0, 0];
    clusters.push({ key: dom, label: meta.label, color: meta.color, x: base[0], y: base[1], z: base[2], count: list.length });

    // Tracts hacia el puente interhemisférico (cuerpo calloso estético)
    dendrites.push({
      from: [0, 0.5, 0],
      via: [base[0] * 0.45, base[1] * 0.75 + 2.8, base[2] * 0.55],
      to: base,
      color: meta.color,
      opacity: 0.28,
    });

    list.forEach((n, i) => {
      const frac = (i + 0.5) / Math.max(1, list.length);
      const phi = Math.acos(1 - 2 * frac);
      const theta = i * golden;
      // Envolvente cortical con pliegues armónicos suaves
      const fold = 1.0 + 0.14 * Math.sin(theta * 3 + phi * 2);
      const localR = (2.2 + Math.cbrt(i + 1) * 2.15) * fold;
      const x = base[0] + Math.sin(phi) * Math.cos(theta) * localR * 0.85;
      const y = base[1] + Math.cos(phi) * localR * 0.78;
      const z = base[2] + Math.sin(phi) * Math.sin(theta) * localR * 1.1;

      const isContra = n.entity_type === "contradiction";
      const isHub = n.entity_type === "research-project" || n.entity_type === "project" || (n.degree || 0) >= 5;
      const stVis = STATUS_VISUALS[(n.status || "").toLowerCase()] ?? STATUS_VISUALS.pending;
      nodes.push({
        id: n.id,
        title: n.title,
        rel_path: n.rel_path,
        domain: dom,
        entity_type: n.entity_type,
        status: n.status || "pending",
        color: isContra ? NEXUS_PALETTE.contradiction : meta.color,
        statusColor: stVis.color,
        statusSymbol: stVis.symbol,
        x,
        y,
        z,
        radius: clamp(0.45 + Math.sqrt(n.degree || 0) * 0.15 + (isHub ? 0.35 : 0), 0.42, 1.4),
        priority: (isHub ? 90 : 0) + (isContra ? 80 : 0) + (n.degree || 0) * 5,
        isHub,
        isContradiction: isContra,
        isValidated: Boolean(n.validated) && n.status === "validated",
        sublabel: `${meta.label} · ${n.entity_type}`,
        raw: n,
      });
    });
  }

  return { nodes, edges, dendrites, clusters, totalBeforeCap, truncated };
}

/**
 * MODO 3 — KNOWLEDGE UNIVERSE
 * Sistemas orbitales, constelaciones y cúmulos astronómicos alrededor del pulsar central SERAPH.
 */
function buildKnowledgeUniverse3D(
  subset: ArchiveNode[],
  edges: Edge3DRecord[],
  totalBeforeCap: number,
  truncated: boolean
): Layout3DResult {
  const nodes: Node3DRecord[] = [];
  const clusters: ClusterAnchor[] = [];
  const dendrites: DendriteFilament[] = [];

  const domKeys = Object.keys(DOMAIN_META).filter((d) => d !== "seraph-memory");
  const byDom = new Map<string, ArchiveNode[]>();
  for (const n of subset) {
    const d = DOMAIN_META[n.domain] ? n.domain : "system";
    const arr = byDom.get(d) ?? [];
    arr.push(n);
    byDom.set(d, arr);
  }

  let dIdx = 0;
  for (const [dom, list] of byDom.entries()) {
    const meta = DOMAIN_META[dom] ?? DOMAIN_META.system;
    const sysAngle = (dIdx / Math.max(1, byDom.size)) * Math.PI * 2;
    const sysR = 19 + (dIdx % 3) * 8.5;
    const sysY = ((dIdx % 2 === 0 ? 1 : -1) * (3.5 + (dIdx % 3) * 2.4));
    const sx = Math.cos(sysAngle) * sysR;
    const sz = Math.sin(sysAngle) * sysR;
    dIdx++;

    clusters.push({ key: dom, label: meta.label, color: meta.color, x: sx, y: sysY, z: sz, count: list.length });
    dendrites.push({
      from: [0, 0, 0],
      via: [sx * 0.5, sysY * 0.5 + 3.2, sz * 0.5],
      to: [sx, sysY, sz],
      color: meta.color,
      opacity: 0.22,
    });

    const tilt = (domKeys.indexOf(dom) % 4) * 0.28 - 0.4;
    list.forEach((n, i) => {
      const orbitR = i === 0 ? 0.5 : 2.8 + Math.sqrt(i) * 2.45;
      const orbAng = i * 2.15 + unitRand(n.id, 3) * 0.5;
      const lx = Math.cos(orbAng) * orbitR;
      const lz = Math.sin(orbAng) * orbitR;
      const ly = Math.sin(orbAng) * orbitR * Math.sin(tilt);

      const isContra = n.entity_type === "contradiction";
      const isHub = i === 0 || n.entity_type === "research-project" || n.entity_type === "project";
      const stVis = STATUS_VISUALS[(n.status || "").toLowerCase()] ?? STATUS_VISUALS.pending;
      nodes.push({
        id: n.id,
        title: n.title,
        rel_path: n.rel_path,
        domain: dom,
        entity_type: n.entity_type,
        status: n.status || "pending",
        color: isContra ? NEXUS_PALETTE.contradiction : meta.color,
        statusColor: stVis.color,
        statusSymbol: stVis.symbol,
        x: sx + lx,
        y: sysY + ly,
        z: sz + lz,
        radius: clamp(0.42 + (isHub ? 0.65 : 0) + Math.sqrt(n.degree || 0) * 0.14, 0.4, 1.6),
        priority: (isHub ? 95 : 0) + (isContra ? 85 : 0) + (n.degree || 0) * 5,
        isHub,
        isContradiction: isContra,
        isValidated: Boolean(n.validated) && n.status === "validated",
        sublabel: `${meta.label} · ${n.entity_type}`,
        raw: n,
      });
    });
  }

  return { nodes, edges, dendrites, clusters, totalBeforeCap, truncated };
}

/**
 * MODO 4 — RESEARCH TREE (claridad estructural prioritaria)
 */
function buildResearchTree3D(data: ResearchTreeData | null): Layout3DResult {
  if (!data || !data.nodes.length) {
    return { nodes: [], edges: [], dendrites: [], clusters: [], totalBeforeCap: 0, truncated: false };
  }
  const nodes: Node3DRecord[] = [];
  const byLevel = new Map<number, typeof data.nodes>();
  let maxLvl = 0;
  for (const m of data.nodes) {
    const lv = m.level || 0;
    maxLvl = Math.max(maxLvl, lv);
    const arr = byLevel.get(lv) ?? [];
    arr.push(m);
    byLevel.set(lv, arr);
  }

  const colGap = 6.8;
  const rowGap = 5.4;
  const startX = -(maxLvl * colGap) / 2;

  for (let lv = 0; lv <= maxLvl; lv++) {
    const col = byLevel.get(lv) ?? [];
    const startY = ((col.length - 1) * rowGap) / 2;
    col.forEach((m, idx) => {
      nodes.push({
        id: m.id,
        title: m.title,
        rel_path: m.rel_path,
        domain: "research",
        entity_type: "milestone",
        status: m.status,
        color: m.status_color || NEXUS_PALETTE.research,
        statusColor: m.status_color || NEXUS_PALETTE.research,
        statusSymbol: m.status_symbol || "○",
        x: startX + lv * colGap,
        y: startY - idx * rowGap + 2.2,
        z: 0,
        radius: 0.92 + Math.min(0.45, (m.weight || 0) * 0.025),
        priority: 85 + (m.validated ? 20 : 0),
        isHub: lv === 0 || m.validated,
        isContradiction: m.status === "blocked" || m.status === "needs-reformulation",
        isValidated: Boolean(m.validated),
        sublabel: `${m.status_symbol} ${m.weight}% · ${m.status_label}`,
        raw: m,
      });
    });
  }

  // Contradicciones y preguntas abiertas en plano inferior bien diferenciado
  const anns = data.annotations ?? [];
  const annStartX = -((anns.length - 1) * 7.5) / 2;
  anns.forEach((a, i) => {
    const isC = a.entity_type === "contradiction";
    nodes.push({
      id: a.id,
      title: a.title,
      rel_path: a.rel_path,
      domain: "research",
      entity_type: a.entity_type,
      status: a.status,
      color: isC ? NEXUS_PALETTE.contradiction : NEXUS_PALETTE.research,
      statusColor: isC ? NEXUS_PALETTE.contradiction : NEXUS_PALETTE.research,
      statusSymbol: isC ? "⚡" : "?",
      x: annStartX + i * 7.5,
      y: -9.5,
      z: 2.2,
      radius: 1.05,
      priority: 110,
      isHub: true,
      isContradiction: isC,
      isValidated: false,
      sublabel: isC ? "Contradicción registrada" : "Pregunta abierta",
      raw: a,
    });
  });

  const edges: Edge3DRecord[] = data.edges.map((e) => ({
    source: e.source,
    target: e.target,
    relation: e.relation,
    aiProposed: false,
    verified: true,
    color: NEXUS_PALETTE.research,
    kind: "dependency",
  }));

  return {
    nodes,
    edges,
    dendrites: [],
    clusters: [{ key: data.project_id, label: data.title, color: NEXUS_PALETTE.research, x: 0, y: 0, z: 0, count: nodes.length }],
    totalBeforeCap: nodes.length,
    truncated: false,
  };
}

/**
 * MODO 5 — COMPETENCY TREE (prerrequisitos reales ascendentes)
 */
function buildCompetencyTree3D(data: CompetencyTreeData | null, domainFilter: string): Layout3DResult {
  if (!data || !data.nodes.length) {
    return { nodes: [], edges: [], dendrites: [], clusters: [], totalBeforeCap: 0, truncated: false };
  }
  let pool = data.nodes;
  if (domainFilter && domainFilter !== "all") {
    pool = pool.filter((c) => c.domain === domainFilter);
  }
  const byLevel = new Map<number, typeof pool>();
  let maxLvl = 0;
  for (const c of pool) {
    const lv = c.level || 0;
    maxLvl = Math.max(maxLvl, lv);
    const arr = byLevel.get(lv) ?? [];
    arr.push(c);
    byLevel.set(lv, arr);
  }

  const nodes: Node3DRecord[] = [];
  const colGap = 6.8;
  const rowGap = 5.4;
  const startX = -(maxLvl * colGap) / 2;

  for (let lv = 0; lv <= maxLvl; lv++) {
    const col = byLevel.get(lv) ?? [];
    const startY = -((col.length - 1) * rowGap) / 2;
    col.forEach((c, idx) => {
      const stateCol = c.acquired
        ? NEXUS_PALETTE.validation
        : c.ready_to_study
        ? NEXUS_PALETTE.physics
        : NEXUS_PALETTE.library;
      const sym = c.acquired ? "●" : c.ready_to_study ? "◐" : "○";
      nodes.push({
        id: c.id,
        title: c.title,
        rel_path: c.rel_path,
        domain: c.domain,
        entity_type: "competency",
        status: c.status,
        color: stateCol,
        statusColor: stateCol,
        statusSymbol: sym,
        x: startX + lv * colGap,
        y: startY + idx * rowGap + lv * 0.9,
        z: (idx % 2 === 0 ? 1 : -1) * 1.1,
        radius: 0.95,
        priority: 90 + (c.ready_to_study ? 15 : 0),
        isHub: c.acquired || c.ready_to_study,
        isContradiction: false,
        isValidated: c.acquired,
        sublabel: c.acquired
          ? "Adquirida"
          : c.ready_to_study
          ? "Lista para estudiar"
          : `Faltan ${c.unmet_prerequisites.length} prerreq.`,
        raw: c,
      });
    });
  }

  const ids = new Set(pool.map((c) => c.id));
  const edges: Edge3DRecord[] = data.edges
    .filter((e) => ids.has(e.source) && ids.has(e.target))
    .map((e) => ({
      source: e.source,
      target: e.target,
      relation: e.relation,
      aiProposed: false,
      verified: true,
      color: NEXUS_PALETTE.academic,
      kind: "dependency",
    }));

  return { nodes, edges, dendrites: [], clusters: [], totalBeforeCap: pool.length, truncated: false };
}

/**
 * MODO 6 — TIMELINE 3D (evolución cronológica helicoidal / espina temporal)
 */
function buildTimeline3D(items: TimelineItem[], domainFilter: string, maxNodes: number): Layout3DResult {
  let pool = items;
  if (domainFilter && domainFilter !== "all") {
    pool = pool.filter((t) => t.domain === domainFilter);
  }
  const totalBeforeCap = pool.length;
  const capped = pool.slice(0, maxNodes);
  const nodes: Node3DRecord[] = [];
  const dendrites: DendriteFilament[] = [];

  const gap = 3.2;
  const startX = -((capped.length - 1) * gap) / 2;

  capped.forEach((t, idx) => {
    const meta = DOMAIN_META[t.domain] ?? DOMAIN_META.system;
    const x = startX + idx * gap;
    const angle = idx * 0.72;
    const y = Math.sin(angle) * 4.8 + (idx % 2 === 0 ? 1.5 : -1.5);
    const z = Math.cos(angle) * 4.2;
    dendrites.push({
      from: [x, 0, 0],
      via: [x, y * 0.5, z * 0.5],
      to: [x, y, z],
      color: t.color || meta.color,
      opacity: 0.4,
    });
    if (idx > 0) {
      dendrites.push({
        from: [startX + (idx - 1) * gap, 0, 0],
        via: [x - gap * 0.5, 0, 0],
        to: [x, 0, 0],
        color: NEXUS_PALETTE.primaryEnergy,
        opacity: 0.55,
      });
    }
    const isContra = t.entity_type === "contradiction";
    nodes.push({
      id: t.id,
      title: t.title,
      rel_path: t.rel_path,
      domain: t.domain,
      entity_type: t.entity_type,
      status: t.status || "",
      color: isContra ? NEXUS_PALETTE.contradiction : t.color || meta.color,
      statusColor: meta.color,
      statusSymbol: "•",
      x,
      y,
      z,
      radius: t.entity_type === "study-session" || isContra ? 0.85 : 0.62,
      priority: 70 - Math.min(40, idx),
      isHub: t.entity_type === "study-session",
      isContradiction: isContra,
      isValidated: t.status === "validated",
      sublabel: `${t.date} · ${t.entity_type}`,
      raw: t,
    });
  });

  return {
    nodes,
    edges: [],
    dendrites,
    clusters: [],
    totalBeforeCap,
    truncated: totalBeforeCap > capped.length,
  };
}
