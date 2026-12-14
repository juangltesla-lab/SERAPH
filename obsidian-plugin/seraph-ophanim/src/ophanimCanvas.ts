import {
  ArchiveEdge,
  ArchiveNode,
  ArchiveViewMode,
  CompetencyTreeData,
  CompetencyTreeNode,
  DOMAIN_META,
  GraphSnapshot,
  ResearchTreeData,
  ResearchTreeNode,
  STATUS_VISUALS,
  TimelineItem,
} from "./types";

interface PositionedItem {
  id: string;
  x: number;
  y: number;
  vx: number;
  vy: number;
  r: number;
  color: string;
  label: string;
  sublabel?: string;
  statusColor?: string;
  statusSymbol?: string;
  kind: "node" | "milestone" | "competency" | "timeline" | "annotation";
  raw: ArchiveNode | ResearchTreeNode | CompetencyTreeNode | TimelineItem | { id: string; title: string; rel_path: string; entity_type: string; status: string; status_color: string };
}

interface PositionedEdge {
  source: string;
  target: string;
  relation: string;
  aiProposed: boolean;
  verified: boolean;
  directed: boolean;
}

export interface CanvasRenderStats {
  rendered: number;
  total: number;
  truncated: boolean;
}

export interface OphanimCanvasCallbacks {
  onSelectNode: (id: string | null) => void;
  onOpenNote: (relPath: string) => void;
  onEyeClick: () => void;
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function hashCode(s: string): number {
  let h = 2166136261;
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}

function drawRoundedRect(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  rad: number
): void {
  const r = Math.min(rad, w / 2, h / 2);
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}

export class OphanimCanvas {
  private canvas: HTMLCanvasElement;
  private ctx: CanvasRenderingContext2D;
  private resizeObserver: ResizeObserver | null = null;
  private rafId: number | null = null;
  private running = false;
  private lastTick = 0;
  private phase = 0;

  private mode: ArchiveViewMode = "ophanim";
  private domainFilter = "all";
  private selectedId: string | null = null;
  private hoveredId: string | null = null;
  private seraphConnected = false;
  private maxNodes = 180;
  private showNeighborsOnly = false;

  private items: PositionedItem[] = [];
  private itemMap: Map<string, PositionedItem> = new Map();
  private edges: PositionedEdge[] = [];
  private renderStats: CanvasRenderStats = { rendered: 0, total: 0, truncated: false };

  private graphData: GraphSnapshot | null = null;
  private researchData: ResearchTreeData | null = null;
  private competencyData: CompetencyTreeData | null = null;
  private timelineData: TimelineItem[] = [];

  private camX = 0;
  private camY = 0;
  private scale = 1;
  private dragging = false;
  private dragMoved = false;
  private dragStartX = 0;
  private dragStartY = 0;
  private camStartX = 0;
  private camStartY = 0;

  private eyeScreenX = 0;
  private eyeScreenY = 0;
  private eyeHitRadius = 38;
  private dirtyLayout = true;

  private onVisibilityChangeBound: () => void;

  constructor(private host: HTMLElement, private callbacks: OphanimCanvasCallbacks) {
    this.canvas = document.createElement("canvas");
    this.canvas.className = "seraph-ophanim-canvas";
    this.host.appendChild(this.canvas);
    const context = this.canvas.getContext("2d");
    if (!context) {
      throw new Error("2D Canvas context unavailable");
    }
    this.ctx = context;

    this.resizeCanvas();
    this.resizeObserver = new ResizeObserver(() => this.resizeCanvas());
    this.resizeObserver.observe(this.host);

    this.onVisibilityChangeBound = () => {
      if (document.hidden) {
        this.pause();
      } else if (this.host.isConnected) {
        this.start();
      }
    };
    document.addEventListener("visibilitychange", this.onVisibilityChangeBound);

    this.bindPointerEvents();
  }

  private resizeCanvas(): void {
    const rect = this.host.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    const w = Math.max(320, Math.floor(rect.width));
    const h = Math.max(260, Math.floor(rect.height));
    if (this.canvas.width !== Math.floor(w * dpr) || this.canvas.height !== Math.floor(h * dpr)) {
      this.canvas.width = Math.floor(w * dpr);
      this.canvas.height = Math.floor(h * dpr);
      this.canvas.style.width = `${w}px`;
      this.canvas.style.height = `${h}px`;
      this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      this.drawFrame();
    }
  }

  private bindPointerEvents(): void {
    this.canvas.addEventListener("mousedown", (e) => {
      if (e.button !== 0) return;
      this.dragging = true;
      this.dragMoved = false;
      this.dragStartX = e.clientX;
      this.dragStartY = e.clientY;
      this.camStartX = this.camX;
      this.camStartY = this.camY;
    });

    window.addEventListener("mousemove", this.onMouseMove);
    window.addEventListener("mouseup", this.onMouseUp);

    this.canvas.addEventListener("dblclick", (e) => {
      const hit = this.hitTest(e.offsetX, e.offsetY);
      if (hit && "rel_path" in hit.raw && hit.raw.rel_path) {
        this.callbacks.onOpenNote(hit.raw.rel_path);
      }
    });

    this.canvas.addEventListener(
      "wheel",
      (e) => {
        e.preventDefault();
        const factor = e.deltaY < 0 ? 1.12 : 0.89;
        this.zoomAt(factor, e.offsetX, e.offsetY);
      },
      { passive: false }
    );
  }

  private onMouseMove = (e: MouseEvent): void => {
    if (this.dragging) {
      const dx = e.clientX - this.dragStartX;
      const dy = e.clientY - this.dragStartY;
      if (Math.hypot(dx, dy) > 3) this.dragMoved = true;
      this.camX = this.camStartX + dx;
      this.camY = this.camStartY + dy;
      this.drawFrame();
      return;
    }
    const rect = this.canvas.getBoundingClientRect();
    const ox = e.clientX - rect.left;
    const oy = e.clientY - rect.top;
    if (ox >= 0 && oy >= 0 && ox <= rect.width && oy <= rect.height) {
      const hit = this.hitTest(ox, oy);
      const nextHover = hit ? hit.id : null;
      if (nextHover !== this.hoveredId) {
        this.hoveredId = nextHover;
        this.canvas.style.cursor = nextHover ? "pointer" : "grab";
        this.drawFrame();
      }
    }
  };

  private onMouseUp = (e: MouseEvent): void => {
    if (!this.dragging) return;
    this.dragging = false;
    if (this.dragMoved) return;

    const rect = this.canvas.getBoundingClientRect();
    const ox = e.clientX - rect.left;
    const oy = e.clientY - rect.top;
    if (ox < 0 || oy < 0 || ox > rect.width || oy > rect.height) return;

    if (this.mode === "ophanim") {
      const dEye = Math.hypot(ox - this.eyeScreenX, oy - this.eyeScreenY);
      if (dEye <= this.eyeHitRadius * clamp(this.scale, 0.7, 1.4)) {
        this.selectedId = null;
        this.callbacks.onEyeClick();
        this.drawFrame();
        return;
      }
    }

    const hit = this.hitTest(ox, oy);
    if (hit) {
      this.selectedId = hit.id;
      this.callbacks.onSelectNode(hit.id);
    } else {
      this.selectedId = null;
      this.callbacks.onSelectNode(null);
    }
    this.drawFrame();
  };

  setMode(mode: ArchiveViewMode): void {
    if (this.mode !== mode) {
      this.mode = mode;
      this.showNeighborsOnly = false;
      this.resetCamera();
      this.dirtyLayout = true;
      this.rebuildLayout();
      this.drawFrame();
    }
  }

  setDomainFilter(domain: string): void {
    if (this.domainFilter !== domain) {
      this.domainFilter = domain || "all";
      this.dirtyLayout = true;
      this.rebuildLayout();
      this.drawFrame();
    }
  }

  setMaxNodes(n: number): void {
    this.maxNodes = clamp(n, 40, 400);
    this.dirtyLayout = true;
    this.rebuildLayout();
    this.drawFrame();
  }

  setSeraphConnected(connected: boolean): void {
    if (this.seraphConnected !== connected) {
      this.seraphConnected = connected;
      this.drawFrame();
    }
  }

  setSelectedId(id: string | null, centerOnNode = false): void {
    this.selectedId = id;
    if (centerOnNode && id) {
      const item = this.itemMap.get(id);
      if (item) {
        const rect = this.canvas.getBoundingClientRect();
        this.camX = rect.width / 2 - item.x * this.scale;
        this.camY = rect.height / 2 - item.y * this.scale;
      }
    }
    this.drawFrame();
  }

  toggleNeighborsExpansion(): boolean {
    this.showNeighborsOnly = !this.showNeighborsOnly;
    this.dirtyLayout = true;
    this.rebuildLayout();
    this.drawFrame();
    return this.showNeighborsOnly;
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
    this.dirtyLayout = true;
    this.rebuildLayout();
    this.drawFrame();
  }

  getRenderStats(): CanvasRenderStats {
    return this.renderStats;
  }

  zoomIn(): void {
    const rect = this.canvas.getBoundingClientRect();
    this.zoomAt(1.2, rect.width / 2, rect.height / 2);
  }

  zoomOut(): void {
    const rect = this.canvas.getBoundingClientRect();
    this.zoomAt(0.83, rect.width / 2, rect.height / 2);
  }

  resetCamera(): void {
    this.camX = 0;
    this.camY = 0;
    this.scale = 1;
    this.drawFrame();
  }

  private zoomAt(factor: number, sx: number, sy: number): void {
    const next = clamp(this.scale * factor, 0.25, 3.2);
    const ratio = next / this.scale;
    this.camX = sx - (sx - this.camX) * ratio;
    this.camY = sy - (sy - this.camY) * ratio;
    this.scale = next;
    this.drawFrame();
  }

  start(): void {
    if (this.running || document.hidden) return;
    this.running = true;
    this.lastTick = performance.now();
    const step = (now: number) => {
      if (!this.running) return;
      const dt = Math.min(0.05, (now - this.lastTick) / 1000);
      this.lastTick = now;
      if (this.mode === "ophanim") {
        this.phase += dt * 0.35;
        this.drawFrame();
      }
      this.rafId = window.requestAnimationFrame(step);
    };
    this.rafId = window.requestAnimationFrame(step);
  }

  pause(): void {
    this.running = false;
    if (this.rafId !== null) {
      window.cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
  }

  dispose(): void {
    this.pause();
    document.removeEventListener("visibilitychange", this.onVisibilityChangeBound);
    window.removeEventListener("mousemove", this.onMouseMove);
    window.removeEventListener("mouseup", this.onMouseUp);
    this.resizeObserver?.disconnect();
    this.canvas.remove();
  }

  private toWorld(sx: number, sy: number): { x: number; y: number } {
    return {
      x: (sx - this.camX) / this.scale,
      y: (sy - this.camY) / this.scale,
    };
  }

  private hitTest(sx: number, sy: number): PositionedItem | null {
    const { x, y } = this.toWorld(sx, sy);
    for (let i = this.items.length - 1; i >= 0; i--) {
      const it = this.items[i];
      if (it.kind === "milestone" || it.kind === "competency") {
        if (Math.abs(x - it.x) <= 96 && Math.abs(y - it.y) <= 28) return it;
      } else {
        if (Math.hypot(x - it.x, y - it.y) <= Math.max(12, it.r + 5)) return it;
      }
    }
    return null;
  }

  private filterGraphNodes(nodes: ArchiveNode[], edges: ArchiveEdge[]): { nodes: ArchiveNode[]; truncated: boolean } {
    let pool = nodes;
    if (this.domainFilter !== "all") {
      pool = pool.filter((n) => n.domain === this.domainFilter);
    }
    if (this.showNeighborsOnly && this.selectedId) {
      const allowed = new Set<string>([this.selectedId]);
      for (const e of edges) {
        if (e.source === this.selectedId) allowed.add(e.target);
        if (e.target === this.selectedId) allowed.add(e.source);
      }
      const focused = pool.filter((n) => allowed.has(n.id));
      if (focused.length > 0) pool = focused;
    }

    const total = pool.length;
    if (total <= this.maxNodes) {
      return { nodes: pool, truncated: false };
    }

    const sorted = [...pool].sort((a, b) => {
      if (a.id === this.selectedId) return -1;
      if (b.id === this.selectedId) return 1;
      const wA = (a.degree || 0) * 3 + (a.entity_type === "research" || a.entity_type === "project" ? 15 : 0);
      const wB = (b.degree || 0) * 3 + (b.entity_type === "research" || b.entity_type === "project" ? 15 : 0);
      return wB - wA || (b.updated || "").localeCompare(a.updated || "");
    });
    return { nodes: sorted.slice(0, this.maxNodes), truncated: true };
  }

  private rebuildLayout(): void {
    if (!this.dirtyLayout) return;
    this.dirtyLayout = false;

    const rect = this.canvas.getBoundingClientRect();
    const cx = Math.max(320, rect.width || 720) / 2;
    const cy = Math.max(260, rect.height || 520) / 2;

    this.items = [];
    this.itemMap.clear();
    this.edges = [];

    if (this.mode === "research-tree") {
      this.layoutResearchTree(cx, cy);
      return;
    }
    if (this.mode === "competency-tree") {
      this.layoutCompetencyTree(cx, cy);
      return;
    }
    if (this.mode === "timeline") {
      this.layoutTimeline(cx, cy);
      return;
    }

    const snap = this.graphData;
    if (!snap) {
      this.renderStats = { rendered: 0, total: 0, truncated: false };
      return;
    }
    const { nodes: visibleNodes, truncated } = this.filterGraphNodes(snap.nodes, snap.edges);
    const totalFiltered =
      this.domainFilter === "all"
        ? snap.nodes.length
        : snap.nodes.filter((n) => n.domain === this.domainFilter).length;
    this.renderStats = { rendered: visibleNodes.length, total: totalFiltered, truncated };

    const visibleIds = new Set(visibleNodes.map((n) => n.id));
    this.edges = snap.edges
      .filter((e) => visibleIds.has(e.source) && visibleIds.has(e.target))
      .map((e) => ({
        source: e.source,
        target: e.target,
        relation: e.relation,
        aiProposed: Boolean(e.ai_proposed),
        verified: e.verified !== false && !e.ai_proposed,
        directed: true,
      }));

    if (this.mode === "ophanim") {
      this.layoutOphanim(visibleNodes, cx, cy);
    } else {
      this.layoutForceGraph(visibleNodes, cx, cy);
    }
  }

  private layoutOphanim(nodes: ArchiveNode[], cx: number, cy: number): void {
    const bySector = new Map<string, ArchiveNode[]>();
    for (const n of nodes) {
      const key = DOMAIN_META[n.domain] ? n.domain : "system";
      const arr = bySector.get(key) ?? [];
      arr.push(n);
      bySector.set(key, arr);
    }

    const baseScale = clamp(Math.min(cx, cy) / 270, 0.72, 1.35);
    for (const [dom, list] of bySector.entries()) {
      const meta = DOMAIN_META[dom] ?? DOMAIN_META.system;
      const baseAngle = (meta.angleDeg * Math.PI) / 180;
      const sorted = [...list].sort((a, b) => (b.degree || 0) - (a.degree || 0));
      sorted.forEach((n, idx) => {
        const ring =
          n.entity_type === "research" || n.entity_type === "project" || idx === 0
            ? 0
            : idx % 3 === 1
            ? 1
            : 2;
        const ringRadius = (ring === 0 ? 112 : ring === 1 ? 178 : 242) * baseScale;
        const fan = (sorted.length > 1 ? (idx - (sorted.length - 1) / 2) * 0.115 : 0);
        const angle = baseAngle + clamp(fan, -0.44, 0.44) + ((hashCode(n.id) % 13) - 6) * 0.008;
        const stVis = STATUS_VISUALS[(n.status || "").toLowerCase()];
        const item: PositionedItem = {
          id: n.id,
          x: cx + Math.cos(angle) * ringRadius,
          y: cy + Math.sin(angle) * ringRadius,
          vx: 0,
          vy: 0,
          r: clamp(6 + Math.sqrt(n.degree || 0) * 1.6 + (ring === 0 ? 3 : 0), 6, 15),
          color: n.color || meta.color,
          label: n.title,
          sublabel: meta.label,
          statusColor: stVis?.color,
          statusSymbol: stVis?.symbol,
          kind: "node",
          raw: n,
        };
        this.items.push(item);
        this.itemMap.set(item.id, item);
      });
    }
  }

  private layoutForceGraph(nodes: ArchiveNode[], cx: number, cy: number): void {
    const pos: PositionedItem[] = nodes.map((n) => {
      const meta = DOMAIN_META[n.domain] ?? DOMAIN_META.system;
      const h = hashCode(n.id);
      const baseAngle = (meta.angleDeg * Math.PI) / 180 + (((h % 100) / 100 - 0.5) * 0.9);
      const dist = 65 + (h % 190);
      return {
        id: n.id,
        x: cx + Math.cos(baseAngle) * dist,
        y: cy + Math.sin(baseAngle) * dist,
        vx: 0,
        vy: 0,
        r: clamp(5.5 + Math.sqrt(n.degree || 0) * 1.7, 5.5, 14),
        color: n.color || meta.color,
        label: n.title,
        sublabel: n.entity_type,
        kind: "node",
        raw: n,
      };
    });

    const pMap = new Map(pos.map((p) => [p.id, p]));
    const iters = nodes.length > 140 ? 45 : 70;
    for (let it = 0; it < iters; it++) {
      for (let i = 0; i < pos.length; i++) {
        const a = pos[i];
        a.vx += (cx - a.x) * 0.008;
        a.vy += (cy - a.y) * 0.008;
        for (let j = i + 1; j < pos.length; j++) {
          const b = pos[j];
          const dx = a.x - b.x;
          const dy = a.y - b.y;
          const d2 = dx * dx + dy * dy + 28;
          if (d2 < 32000) {
            const f = 820 / d2;
            const d = Math.sqrt(d2);
            const fx = (dx / d) * f;
            const fy = (dy / d) * f;
            a.vx += fx;
            a.vy += fy;
            b.vx -= fx;
            b.vy -= fy;
          }
        }
      }
      for (const e of this.edges) {
        const s = pMap.get(e.source);
        const t = pMap.get(e.target);
        if (!s || !t) continue;
        const dx = t.x - s.x;
        const dy = t.y - s.y;
        const d = Math.hypot(dx, dy) || 1;
        const targetLen = 84;
        const f = (d - targetLen) * 0.038;
        const fx = (dx / d) * f;
        const fy = (dy / d) * f;
        s.vx += fx;
        s.vy += fy;
        t.vx -= fx;
        t.vy -= fy;
      }
      for (const p of pos) {
        p.x += clamp(p.vx, -16, 16);
        p.y += clamp(p.vy, -16, 16);
        p.vx *= 0.62;
        p.vy *= 0.62;
      }
    }

    this.items = pos;
    this.itemMap = pMap;
  }

  private layoutResearchTree(cx: number, cy: number): void {
    const data = this.researchData;
    if (!data || !data.nodes.length) {
      this.renderStats = { rendered: 0, total: 0, truncated: false };
      return;
    }

    const byLevel = new Map<number, ResearchTreeNode[]>();
    let maxLvl = 0;
    for (const nd of data.nodes) {
      const lv = nd.level || 0;
      maxLvl = Math.max(maxLvl, lv);
      const arr = byLevel.get(lv) ?? [];
      arr.push(nd);
      byLevel.set(lv, arr);
    }

    const colGap = 235;
    const rowGap = 82;
    const startX = cx - (maxLvl * colGap) / 2;

    for (let lv = 0; lv <= maxLvl; lv++) {
      const col = byLevel.get(lv) ?? [];
      const startY = cy - ((col.length - 1) * rowGap) / 2;
      col.forEach((nd, idx) => {
        const item: PositionedItem = {
          id: nd.id,
          x: startX + lv * colGap,
          y: startY + idx * rowGap,
          vx: 0,
          vy: 0,
          r: 14,
          color: nd.status_color || "#60A5FA",
          statusColor: nd.status_color,
          statusSymbol: nd.status_symbol,
          label: nd.title,
          sublabel: `${nd.weight}% · ${nd.status_label}`,
          kind: "milestone",
          raw: nd,
        };
        this.items.push(item);
        this.itemMap.set(item.id, item);
      });
    }

    // Mostrar contradicciones y preguntas abiertas en franja inferior
    const anns = data.annotations ?? [];
    const annStartX = cx - ((anns.length - 1) * 230) / 2;
    anns.forEach((ann, idx) => {
      const item: PositionedItem = {
        id: ann.id,
        x: annStartX + idx * 230,
        y: cy + 205,
        vx: 0,
        vy: 0,
        r: 12,
        color: ann.status_color || "#EF4444",
        statusColor: ann.status_color,
        statusSymbol: ann.entity_type === "contradiction" ? "⚡" : "?",
        label: ann.title,
        sublabel: ann.entity_type === "contradiction" ? "Contradicción científica" : "Pregunta abierta",
        kind: "annotation",
        raw: ann,
      };
      this.items.push(item);
      this.itemMap.set(item.id, item);
    });

    this.edges = data.edges.map((e) => ({
      source: e.source,
      target: e.target,
      relation: e.relation,
      aiProposed: false,
      verified: true,
      directed: true,
    }));
    this.renderStats = {
      rendered: this.items.length,
      total: this.items.length,
      truncated: false,
    };
  }

  private layoutCompetencyTree(cx: number, cy: number): void {
    const data = this.competencyData;
    if (!data || !data.nodes.length) {
      this.renderStats = { rendered: 0, total: 0, truncated: false };
      return;
    }

    let pool = data.nodes;
    if (this.domainFilter !== "all") {
      pool = pool.filter((c) => c.domain === this.domainFilter);
    }

    const byLevel = new Map<number, CompetencyTreeNode[]>();
    let maxLvl = 0;
    for (const c of pool) {
      const lv = c.level || 0;
      maxLvl = Math.max(maxLvl, lv);
      const arr = byLevel.get(lv) ?? [];
      arr.push(c);
      byLevel.set(lv, arr);
    }

    const colGap = 235;
    const rowGap = 78;
    const startX = cx - (maxLvl * colGap) / 2;

    for (let lv = 0; lv <= maxLvl; lv++) {
      const col = byLevel.get(lv) ?? [];
      const startY = cy - ((col.length - 1) * rowGap) / 2;
      col.forEach((c, idx) => {
        const meta = DOMAIN_META[c.domain] ?? DOMAIN_META.academic;
        const stCol = c.acquired ? "#22C55E" : c.ready_to_study ? "#38BDF8" : "#94A3B8";
        const stSym = c.acquired ? "●" : c.ready_to_study ? "◐" : "○";
        const item: PositionedItem = {
          id: c.id,
          x: startX + lv * colGap,
          y: startY + idx * rowGap,
          vx: 0,
          vy: 0,
          r: 13,
          color: meta.color,
          statusColor: stCol,
          statusSymbol: stSym,
          label: c.title,
          sublabel: c.acquired
            ? "Adquirida"
            : c.ready_to_study
            ? "Lista para estudiar"
            : `Faltan ${c.unmet_prerequisites.length} prerreq.`,
          kind: "competency",
          raw: c,
        };
        this.items.push(item);
        this.itemMap.set(item.id, item);
      });
    }

    const visibleIds = new Set(pool.map((c) => c.id));
    this.edges = data.edges
      .filter((e) => visibleIds.has(e.source) && visibleIds.has(e.target))
      .map((e) => ({
        source: e.source,
        target: e.target,
        relation: e.relation,
        aiProposed: false,
        verified: true,
        directed: true,
      }));
    this.renderStats = {
      rendered: this.items.length,
      total: pool.length,
      truncated: false,
    };
  }

  private layoutTimeline(cx: number, cy: number): void {
    let items = this.timelineData;
    if (this.domainFilter !== "all") {
      items = items.filter((t) => t.domain === this.domainFilter);
    }
    const capped = items.slice(0, this.maxNodes);
    this.renderStats = {
      rendered: capped.length,
      total: items.length,
      truncated: items.length > capped.length,
    };
    const gap = 140;
    const startX = cx - ((capped.length - 1) * gap) / 2;
    capped.forEach((t, idx) => {
      const above = idx % 2 === 0 ? -1 : 1;
      const tier = 58 + (idx % 3) * 44;
      const item: PositionedItem = {
        id: t.id,
        x: startX + idx * gap,
        y: cy + above * tier,
        vx: 0,
        vy: 0,
        r: 9,
        color: t.color || (DOMAIN_META[t.domain]?.color ?? "#94A3B8"),
        label: t.title,
        sublabel: `${t.date} · ${t.entity_type}`,
        kind: "timeline",
        raw: t,
      };
      this.items.push(item);
      this.itemMap.set(item.id, item);
    });
  }

  private drawFrame(): void {
    const rect = this.canvas.getBoundingClientRect();
    const w = Math.max(320, rect.width || 720);
    const h = Math.max(260, rect.height || 520);
    const ctx = this.ctx;

    // Fondo espacial #080910
    ctx.fillStyle = "#080910";
    ctx.fillRect(0, 0, w, h);

    // Aura radial sutil
    const aura = ctx.createRadialGradient(w / 2, h / 2, 12, w / 2, h / 2, Math.max(w, h) * 0.55);
    aura.addColorStop(0, "rgba(139, 92, 246, 0.13)");
    aura.addColorStop(0.5, "rgba(20, 20, 33, 0.35)");
    aura.addColorStop(1, "rgba(8, 9, 16, 0)");
    ctx.fillStyle = aura;
    ctx.fillRect(0, 0, w, h);

    ctx.save();
    ctx.translate(this.camX, this.camY);
    ctx.scale(this.scale, this.scale);

    const cx = w / 2;
    const cy = h / 2;

    if (this.mode === "ophanim") {
      this.drawOphanimRings(ctx, cx, cy);
    } else if (this.mode === "timeline") {
      this.drawTimelineSpine(ctx, cx, cy);
    }

    this.drawEdges(ctx);
    this.drawNodes(ctx);

    if (this.mode === "ophanim") {
      this.drawSeraphEye(ctx, cx, cy);
      this.eyeScreenX = cx * this.scale + this.camX;
      this.eyeScreenY = cy * this.scale + this.camY;
    }

    ctx.restore();
  }

  private drawOphanimRings(ctx: CanvasRenderingContext2D, cx: number, cy: number): void {
    const baseScale = clamp(Math.min(cx, cy) / 270, 0.72, 1.35);
    const radii = [112, 178, 242].map((r) => r * baseScale);

    // Radios sutiles de sector por dominio
    for (const [dom, meta] of Object.entries(DOMAIN_META)) {
      if (dom === "seraph-memory") continue;
      const rad = (meta.angleDeg * Math.PI) / 180;
      const outer = radii[2] + 32;
      ctx.beginPath();
      ctx.moveTo(cx + Math.cos(rad) * 44, cy + Math.sin(rad) * 44);
      ctx.lineTo(cx + Math.cos(rad) * outer, cy + Math.sin(rad) * outer);
      ctx.strokeStyle = `${meta.color}24`;
      ctx.lineWidth = 1;
      ctx.stroke();

      ctx.fillStyle = `${meta.color}b8`;
      ctx.font = "600 10px Inter, system-ui, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(meta.label.toUpperCase(), cx + Math.cos(rad) * (outer + 14), cy + Math.sin(rad) * (outer + 14));
    }

    // Anillos concéntricos e intersecados estilo Ophanim
    radii.forEach((rad, i) => {
      ctx.save();
      ctx.translate(cx, cy);
      ctx.rotate((i % 2 === 0 ? 1 : -1) * this.phase * (0.25 + i * 0.1));
      ctx.beginPath();
      ctx.arc(0, 0, rad, 0, Math.PI * 2);
      ctx.strokeStyle = i === 0 ? "rgba(139, 92, 246, 0.42)" : "rgba(148, 163, 184, 0.2)";
      ctx.setLineDash(i === 1 ? [8, 6] : []);
      ctx.lineWidth = i === 0 ? 1.5 : 1;
      ctx.stroke();

      // Anillo elíptico entrelazado
      ctx.scale(1, 0.48);
      ctx.rotate(0.55 + i * 0.4);
      ctx.beginPath();
      ctx.arc(0, 0, rad * 0.96, 0, Math.PI * 2);
      ctx.strokeStyle = "rgba(251, 191, 36, 0.14)";
      ctx.setLineDash([]);
      ctx.lineWidth = 1;
      ctx.stroke();
      ctx.restore();
    });
  }

  private drawSeraphEye(ctx: CanvasRenderingContext2D, cx: number, cy: number): void {
    const rOuter = 36;
    ctx.save();
    ctx.translate(cx, cy);

    const glow = ctx.createRadialGradient(0, 0, 4, 0, 0, rOuter + 18);
    glow.addColorStop(0, "rgba(139, 92, 246, 0.45)");
    glow.addColorStop(0.6, "rgba(96, 165, 250, 0.16)");
    glow.addColorStop(1, "rgba(8, 9, 16, 0)");
    ctx.fillStyle = glow;
    ctx.beginPath();
    ctx.arc(0, 0, rOuter + 18, 0, Math.PI * 2);
    ctx.fill();

    // Anillo dorado-violeta orbital del ojo
    ctx.save();
    ctx.rotate(-this.phase * 0.6);
    ctx.beginPath();
    ctx.ellipse(0, 0, rOuter + 7, (rOuter + 7) * 0.62, 0.45, 0, Math.PI * 2);
    ctx.strokeStyle = "rgba(251, 191, 36, 0.52)";
    ctx.lineWidth = 1.4;
    ctx.stroke();
    ctx.restore();

    // Almendra / Vesica del Ojo SERAPH
    ctx.beginPath();
    ctx.moveTo(-rOuter, 0);
    ctx.quadraticCurveTo(0, -rOuter * 0.72, rOuter, 0);
    ctx.quadraticCurveTo(0, rOuter * 0.72, -rOuter, 0);
    ctx.closePath();
    ctx.fillStyle = "#141421";
    ctx.fill();
    ctx.strokeStyle = this.seraphConnected ? "#8B5CF6" : "#64748B";
    ctx.lineWidth = 2;
    ctx.stroke();

    // Iris
    ctx.beginPath();
    ctx.arc(0, 0, 14, 0, Math.PI * 2);
    ctx.fillStyle = this.seraphConnected ? "#60A5FA" : "#8B5CF6";
    ctx.fill();

    // Pupila
    ctx.beginPath();
    ctx.arc(0, 0, 6.2, 0, Math.PI * 2);
    ctx.fillStyle = "#080910";
    ctx.fill();

    // Destello especular
    ctx.beginPath();
    ctx.arc(-4, -4, 2.2, 0, Math.PI * 2);
    ctx.fillStyle = "#E9D5FF";
    ctx.fill();

    ctx.fillStyle = "#E9D5FF";
    ctx.font = "700 10px Inter, system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("SERAPH EYE", 0, rOuter + 20);
    ctx.restore();
  }

  private drawTimelineSpine(ctx: CanvasRenderingContext2D, cx: number, cy: number): void {
    const span = Math.max(600, this.items.length * 145);
    ctx.beginPath();
    ctx.moveTo(cx - span / 2, cy);
    ctx.lineTo(cx + span / 2, cy);
    ctx.strokeStyle = "rgba(139, 92, 246, 0.45)";
    ctx.lineWidth = 2;
    ctx.stroke();

    for (const it of this.items) {
      ctx.beginPath();
      ctx.moveTo(it.x, cy);
      ctx.lineTo(it.x, it.y);
      ctx.strokeStyle = `${it.color}66`;
      ctx.lineWidth = 1.2;
      ctx.stroke();
    }
  }

  private drawEdges(ctx: CanvasRenderingContext2D): void {
    const activeId = this.selectedId || this.hoveredId;
    for (const e of this.edges) {
      const s = this.itemMap.get(e.source);
      const t = this.itemMap.get(e.target);
      if (!s || !t) continue;
      const isHighlighted = activeId && (e.source === activeId || e.target === activeId);
      ctx.save();
      ctx.beginPath();
      ctx.moveTo(s.x, s.y);
      ctx.lineTo(t.x, t.y);
      if (e.aiProposed) {
        ctx.setLineDash([4, 4]);
      }
      if (isHighlighted) {
        ctx.strokeStyle = e.aiProposed ? "rgba(251, 191, 36, 0.85)" : "rgba(167, 139, 250, 0.88)";
        ctx.lineWidth = 1.8;
      } else {
        ctx.strokeStyle = activeId
          ? "rgba(148, 163, 184, 0.1)"
          : e.aiProposed
          ? "rgba(251, 191, 36, 0.28)"
          : "rgba(148, 163, 184, 0.24)";
        ctx.lineWidth = 1;
      }
      ctx.stroke();

      if (e.directed && (this.mode === "research-tree" || this.mode === "competency-tree" || isHighlighted)) {
        const ang = Math.atan2(t.y - s.y, t.x - s.x);
        const pad = t.kind === "milestone" || t.kind === "competency" ? 96 : t.r + 3;
        const ax = t.x - Math.cos(ang) * Math.min(pad, Math.hypot(t.x - s.x, t.y - s.y) * 0.45);
        const ay = t.y - Math.sin(ang) * Math.min(pad, Math.hypot(t.x - s.x, t.y - s.y) * 0.45);
        ctx.beginPath();
        ctx.moveTo(ax, ay);
        ctx.lineTo(ax - Math.cos(ang - 0.35) * 7, ay - Math.sin(ang - 0.35) * 7);
        ctx.lineTo(ax - Math.cos(ang + 0.35) * 7, ay - Math.sin(ang + 0.35) * 7);
        ctx.closePath();
        ctx.fillStyle = isHighlighted ? "#A78BFA" : "rgba(148, 163, 184, 0.5)";
        ctx.fill();
      }
      ctx.restore();
    }
  }

  private drawNodes(ctx: CanvasRenderingContext2D): void {
    const activeId = this.selectedId || this.hoveredId;
    const neighborSet = new Set<string>();
    if (activeId) {
      neighborSet.add(activeId);
      for (const e of this.edges) {
        if (e.source === activeId) neighborSet.add(e.target);
        if (e.target === activeId) neighborSet.add(e.source);
      }
    }

    for (const it of this.items) {
      const isSelected = it.id === this.selectedId;
      const isHovered = it.id === this.hoveredId;
      const dimmed = Boolean(activeId && !neighborSet.has(it.id) && this.mode !== "research-tree" && this.mode !== "competency-tree");

      ctx.save();
      ctx.globalAlpha = dimmed ? 0.25 : 1;

      if (it.kind === "milestone" || it.kind === "competency") {
        const w = 186;
        const h = 52;
        const x = it.x - w / 2;
        const y = it.y - h / 2;
        drawRoundedRect(ctx, x, y, w, h, 8);
        ctx.fillStyle = "#141421";
        ctx.fill();
        ctx.lineWidth = isSelected || isHovered ? 2 : 1.2;
        ctx.strokeStyle = isSelected ? "#8B5CF6" : it.statusColor || it.color;
        ctx.stroke();

        // Insignia de estado (independiente del color de dominio)
        ctx.fillStyle = it.statusColor || it.color;
        ctx.font = "700 12px Inter, system-ui, sans-serif";
        ctx.textAlign = "left";
        ctx.fillText(it.statusSymbol || "○", x + 10, y + 21);

        ctx.fillStyle = "#F1F5F9";
        ctx.font = "600 11px Inter, system-ui, sans-serif";
        const clipped = it.label.length > 23 ? `${it.label.slice(0, 21)}…` : it.label;
        ctx.fillText(clipped, x + 26, y + 21);

        if (it.sublabel) {
          ctx.fillStyle = "#94A3B8";
          ctx.font = "500 10px Inter, system-ui, sans-serif";
          ctx.fillText(it.sublabel, x + 10, y + 39);
        }
      } else {
        if (isSelected || isHovered) {
          ctx.beginPath();
          ctx.arc(it.x, it.y, it.r + 6, 0, Math.PI * 2);
          ctx.fillStyle = `${it.color}36`;
          ctx.fill();
        }
        ctx.beginPath();
        ctx.arc(it.x, it.y, it.r, 0, Math.PI * 2);
        ctx.fillStyle = it.color;
        ctx.fill();
        ctx.lineWidth = isSelected ? 2.2 : 1;
        ctx.strokeStyle = isSelected ? "#F8FAFC" : "#080910";
        ctx.stroke();

        // Pequeño indicador de estado epistemológico cuando aplica
        if (it.statusColor) {
          ctx.beginPath();
          ctx.arc(it.x + it.r * 0.72, it.y - it.r * 0.72, 3.2, 0, Math.PI * 2);
          ctx.fillStyle = it.statusColor;
          ctx.fill();
        }

        const showLabel = isSelected || isHovered || this.scale >= 1.12 || it.r >= 9.5 || this.mode === "timeline";
        if (showLabel) {
          ctx.fillStyle = isSelected || isHovered ? "#F8FAFC" : "#CBD5E1";
          ctx.font = `${isSelected ? "600 " : "500 "}10px Inter, system-ui, sans-serif`;
          ctx.textAlign = "center";
          const txt = it.label.length > 26 ? `${it.label.slice(0, 24)}…` : it.label;
          ctx.fillText(txt, it.x, it.y + it.r + 13);
        }
      }

      ctx.restore();
    }
  }
}
