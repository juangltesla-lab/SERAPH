import { ItemView, Notice, TFile, WorkspaceLeaf } from "obsidian";
import { Ophanim3DScene, ScenePerfMetrics } from "./ophanim3d";
import type { SeraphArchiveClient } from "./seraphClient";
import {
  ArchiveEventEnvelope,
  ArchiveNode,
  ArchiveViewMode,
  CompetencyTreeData,
  DashboardSummary,
  DOMAIN_META,
  EPISTEMIC_OUTCOME_VISUALS,
  GraphicsQuality,
  GraphSnapshot,
  INDEPENDENT_STATE_FILTERS,
  InspectorMode,
  MACRO_DOMAIN_LIST,
  normalizeViewMode,
  OphanimPluginSettings,
  RELATION_OPTIONS,
  ResearchTreeData,
  resolveMacroDomain,
  STATUS_VISUALS,
  TimelineItem,
} from "./types";
import type { LocalVaultReader } from "./vaultReader";

export const VIEW_TYPE_OPHANIM = "seraph-ophanim-view";

export interface OphanimHostDeps {
  getSettings: () => OphanimPluginSettings;
  saveSettings: () => Promise<void>;
  vaultReader: LocalVaultReader;
  client: SeraphArchiveClient;
}

export class OphanimView extends ItemView {
  private scene3d: Ophanim3DScene | null = null;
  private mode: ArchiveViewMode = "ophanim";
  private inspectorMode: InspectorMode = "eye";
  private inspectorOpen = false;
  private activityOpen = false;
  private isFullscreen = false;

  private domainFilter = "all";
  private stateFilter = "all";
  private selectedId: string | null = null;

  private dashboardData: DashboardSummary | null = null;
  private graphData: GraphSnapshot | null = null;
  private researchData: ResearchTreeData | null = null;
  private competencyData: CompetencyTreeData | null = null;
  private timelineData: TimelineItem[] = [];
  private timelineFilter: Record<string, string> | null = null;

  private seraphConnected = false;
  private connectionText = "Modo local Obsidian";
  private lastPerf: ScenePerfMetrics | null = null;
  private activityLog: Array<{ ts: string; type: string; text: string; entityId?: string; kind?: string }> = [];

  private rootEl!: HTMLElement;
  private statusPillEl!: HTMLElement;
  private hudPillEl!: HTMLElement;
  private inspectorDrawerEl!: HTMLElement;
  private inspectorBodyEl!: HTMLElement;
  private activityDrawerEl!: HTMLElement;
  private activityBodyEl!: HTMLElement;
  private searchResultsEl!: HTMLElement;
  private searchInputEl!: HTMLInputElement;
  private projectSelectEl!: HTMLSelectElement;
  private domainSelectEl!: HTMLSelectElement;
  private qualitySelectEl!: HTMLSelectElement;
  private modeButtons: Map<ArchiveViewMode, HTMLButtonElement> = new Map();
  private tabButtons: Map<InspectorMode, HTMLButtonElement> = new Map();
  private refreshDebounce: number | null = null;
  private refreshing: Promise<void> | null = null;
  private refreshAgain = false;
  private focusGeneration = 0;
  private recording = false;
  private keydownHandlerBound: ((e: KeyboardEvent) => void) | null = null;

  constructor(leaf: WorkspaceLeaf, private deps: OphanimHostDeps) {
    super(leaf);
  }

  getViewType(): string {
    return VIEW_TYPE_OPHANIM;
  }

  getDisplayText(): string {
    return "SERAPH Ophanim — Cognitive Nexus";
  }

  getIcon(): string {
    return "eye";
  }

  async onOpen(): Promise<void> {
    const root = this.contentEl;
    this.rootEl = root;
    root.empty();
    root.addClass("seraph-nexus-root");

    // 1. Lienzo WebGL 3D a pantalla completa del contenedor (protagonista 80–100 %)
    const stageHost = root.createDiv({ cls: "seraph-3d-stage" });

    // 2. Barra superior flotante ultracompacta (~42 px)
    const topBar = root.createDiv({ cls: "seraph-topbar" });

    const leftGrp = topBar.createDiv({ cls: "seraph-top-left" });
    const brand = leftGrp.createDiv({ cls: "seraph-brand-chip" });
    brand.createSpan({ cls: "seraph-eye-dot", text: "◉" });
    brand.createSpan({ cls: "seraph-brand-name", text: "OPHANIM" });
    brand.addEventListener("click", () => {
      this.openInspector("eye");
      this.scene3d?.resetCamera();
    });

    this.statusPillEl = leftGrp.createEl("button", {
      cls: "seraph-conn-pill offline",
      text: "Local",
      title: this.connectionText,
    });
    this.statusPillEl.addEventListener("click", () => this.openInspector("diagnostics"));

    const modeGrp = topBar.createDiv({ cls: "seraph-mode-strip" });
    const modes: Array<[ArchiveViewMode, string]> = [
      ["ophanim", "Ophanim"],
      ["neural-brain", "Brain"],
      ["knowledge-universe", "Universe"],
      ["research-tree", "Research"],
      ["competency-tree", "Competencias"],
      ["timeline", "Timeline"],
    ];
    for (const [m, label] of modes) {
      const btn = modeGrp.createEl("button", { cls: "seraph-mode-pill", text: label });
      if (m === this.mode) btn.addClass("active");
      btn.addEventListener("click", () => void this.setMode(m));
      this.modeButtons.set(m, btn);
    }

    const rightGrp = topBar.createDiv({ cls: "seraph-top-right" });
    const searchWrap = rightGrp.createDiv({ cls: "seraph-search-wrap" });
    this.searchInputEl = searchWrap.createEl("input", {
      cls: "seraph-search-input",
      type: "text",
      placeholder: "Buscar (/)…",
    });
    this.searchResultsEl = searchWrap.createDiv({ cls: "seraph-search-results hidden" });
    this.searchInputEl.addEventListener("input", () => void this.handleSearchInput());
    this.searchInputEl.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        this.searchResultsEl.addClass("hidden");
        this.scene3d?.setSearchHighlights([]);
      }
    });

    this.domainSelectEl = rightGrp.createEl("select", { cls: "seraph-mini-select", title: "Filtrar macro-dominio (12 regiones)" });
    this.domainSelectEl.createEl("option", { value: "all", text: "12 Dominios" });
    for (const md of MACRO_DOMAIN_LIST) {
      this.domainSelectEl.createEl("option", { value: md.id, text: md.shortLabel });
    }
    this.domainSelectEl.addEventListener("change", () => {
      this.domainFilter = this.domainSelectEl.value;
      this.scene3d?.setDomainFilter(this.domainFilter);
      this.pushWorkspaceContext();
    });

    this.projectSelectEl = rightGrp.createEl("select", { cls: "seraph-mini-select", title: "Investigación activa" });
    this.projectSelectEl.createEl("option", { value: "project-phi", text: "Campo Φ" });
    this.projectSelectEl.value = this.deps.getSettings().selectedProjectId || "project-phi";
    this.projectSelectEl.addEventListener("change", async () => {
      this.deps.getSettings().selectedProjectId = this.projectSelectEl.value;
      await this.deps.saveSettings();
      await this.refreshData();
      this.pushWorkspaceContext();
    });

    this.qualitySelectEl = rightGrp.createEl("select", { cls: "seraph-mini-select", title: "Calidad WebGL" });
    for (const [q, lbl] of [
      ["eco", "Eco"],
      ["balanced", "Balanced"],
      ["cinematic", "Cinematic"],
    ] as Array<[GraphicsQuality, string]>) {
      this.qualitySelectEl.createEl("option", { value: q, text: lbl });
    }
    this.qualitySelectEl.value = this.deps.getSettings().graphicsQuality || "balanced";
    this.qualitySelectEl.addEventListener("change", async () => {
      const q = this.qualitySelectEl.value as GraphicsQuality;
      this.deps.getSettings().graphicsQuality = q;
      await this.deps.saveSettings();
      this.scene3d?.setQuality(q);
      this.pushWorkspaceContext();
    });

    const resetBtn = rightGrp.createEl("button", { cls: "seraph-icon-btn", text: "1:1", title: "Restablecer cámara (R)" });
    resetBtn.addEventListener("click", () => this.scene3d?.resetCamera());

    const fsBtn = rightGrp.createEl("button", { cls: "seraph-icon-btn", text: "⛶", title: "Pantalla completa" });
    fsBtn.addEventListener("click", () => this.toggleFullscreen());

    const inspToggleBtn = rightGrp.createEl("button", { cls: "seraph-icon-btn", text: "Panel", title: "Abrir/ocultar inspector (I)" });
    inspToggleBtn.addEventListener("click", () => this.toggleInspector());

    // 3. HUD Cognitivo compacto inferior izquierdo + botón de actividad
    const bottomBar = root.createDiv({ cls: "seraph-bottom-hud" });
    this.hudPillEl = bottomBar.createDiv({ cls: "seraph-hud-pill", text: "Inicializando motor 3D…" });

    const bottomActions = bottomBar.createDiv({ cls: "seraph-hud-actions" });
    const back = bottomActions.createEl("button", { cls:"seraph-icon-btn", text:"↶", title:"Volver al encuadre anterior" });
    back.onclick = () => { this.scene3d?.backToOverview(); this.setInspectorOpen(false); };
    const clip = bottomActions.createEl("button",{cls:"seraph-icon-btn",text:"◉",title:"Grabar 15 s de la escena 3D sin audio en la carpeta de capturas de Ophanim"});
    clip.onclick = async () => {
      if (this.recording || !this.scene3d) return;
      this.recording=true;
      clip.setText("15 s");
      try {
        const video=await this.scene3d.captureClip();
        const folder = this.app.vault.configDir + "/ophanim-capturas";
        if (!await this.app.vault.adapter.exists(folder)) await this.app.vault.adapter.mkdir(folder);
        const file = folder + "/ophanim-" + Date.now() + ".webm";
        await this.app.vault.adapter.writeBinary(file,video);
        new Notice("Grabación guardada en " + file);
      } catch(e) { new Notice("No se pudo guardar el vídeo. " + String(e)); }
      finally { this.recording=false; clip.setText("◉"); }
    };
    const zOut = bottomActions.createEl("button", { cls: "seraph-icon-btn", text: "−", title: "Alejar" });
    const zIn = bottomActions.createEl("button", { cls: "seraph-icon-btn", text: "+", title: "Acercar" });
    const isoBtn = bottomActions.createEl("button", { cls: "seraph-icon-btn", text: "Vecindario", title: "Aislar vecindario" });
    const actBtn = bottomActions.createEl("button", { cls: "seraph-icon-btn", text: "Actividad", title: "Panel de actividad real (A)" });
    zOut.addEventListener("click", () => this.scene3d?.zoomStep(1.22));
    zIn.addEventListener("click", () => this.scene3d?.zoomStep(0.82));
    isoBtn.addEventListener("click", () => {
      const active = this.scene3d?.toggleNeighborsIsolation();
      isoBtn.toggleClass("active", Boolean(active));
    });
    actBtn.addEventListener("click", () => this.toggleActivityDrawer());

    // 4. Panel lateral flotante plegable (Inspector contextual / Estado SERAPH Eye / Acciones)
    this.inspectorDrawerEl = root.createDiv({ cls: "seraph-inspector-drawer collapsed" });
    const inspHead = this.inspectorDrawerEl.createDiv({ cls: "seraph-drawer-head" });
    const tabsWrap = inspHead.createDiv({ cls: "seraph-drawer-tabs" });
    const tabs: Array<[InspectorMode, string]> = [
      ["eye", "Núcleo"],
      ["node", "Entidad"],
      ["actions", "Acciones"],
      ["diagnostics", "Sync"],
    ];
    for (const [tb, lbl] of tabs) {
      const b = tabsWrap.createEl("button", { cls: "seraph-drawer-tab", text: lbl });
      if (tb === this.inspectorMode) b.addClass("active");
      b.addEventListener("click", () => this.openInspector(tb));
      this.tabButtons.set(tb, b);
    }
    const closeInsp = inspHead.createEl("button", { cls: "seraph-close-btn", text: "✕", title: "Plegar inspector" });
    closeInsp.addEventListener("click", () => this.setInspectorOpen(false));
    this.inspectorBodyEl = this.inspectorDrawerEl.createDiv({ cls: "seraph-drawer-body" });

    // 5. Panel inferior plegable de actividad real
    this.activityDrawerEl = root.createDiv({ cls: "seraph-activity-drawer collapsed" });
    const actHead = this.activityDrawerEl.createDiv({ cls: "seraph-drawer-head" });
    actHead.createSpan({ cls: "seraph-activity-title", text: "Actividad cognitiva y eventos reales" });
    const closeAct = actHead.createEl("button", { cls: "seraph-close-btn", text: "✕" });
    closeAct.addEventListener("click", () => this.toggleActivityDrawer(false));
    this.activityBodyEl = this.activityDrawerEl.createDiv({ cls: "seraph-activity-body" });

    // 6. Instanciar escena WebGL 3D (Three.js)
    const settings = this.deps.getSettings();
    this.scene3d = new Ophanim3DScene(stageHost, {
      onSelectNode: (id) => {
        this.selectedId = id;
        if (id) {
          this.openInspector("node");
        } else {
          this.renderInspector();
        }
        this.pushWorkspaceContext();
      },
      onOpenNote: (relPath) => void this.openNoteInObsidian(relPath),
      onEyeClick: () => {
        this.selectedId = null;
        this.openInspector("eye");
        this.pushWorkspaceContext();
      },
      onMetrics: (m) => {
        this.lastPerf = m;
        this.updateHud();
      },
    });
    this.scene3d.setQuality(settings.graphicsQuality || "balanced");
    this.scene3d.setReducedMotion(Boolean(settings.reducedMotion));
    this.scene3d.setShowLabels(settings.showLabels !== false);
    this.scene3d.setMaxNodes(settings.maxRenderedNodes || 1500);
    this.scene3d.setBeatSeconds((settings as typeof settings & {beatSeconds?:number}).beatSeconds ?? 2.5);
    this.scene3d.start();

    // 7. Atajos de teclado dentro de la vista
    this.keydownHandlerBound = (e: KeyboardEvent) => {
      if (!this.rootEl.isConnected) return;
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      if (e.key === "/") {
        e.preventDefault();
        this.searchInputEl.focus();
      } else if (e.key === "r" || e.key === "R") {
        this.scene3d?.resetCamera();
      } else if (e.key === "f" || e.key === "F") {
        if (this.selectedId) this.scene3d?.focusNode(this.selectedId);
      } else if (e.key === "i" || e.key === "I") {
        this.toggleInspector();
      } else if (e.key === "a" || e.key === "A") {
        this.toggleActivityDrawer();
      } else if (e.key === "1") {
        void this.setMode("ophanim");
      } else if (e.key === "2") {
        void this.setMode("neural-brain");
      } else if (e.key === "3") {
        void this.setMode("knowledge-universe");
      } else if (e.key === "4") {
        void this.setMode("research-tree");
      } else if (e.key === "5") {
        void this.setMode("competency-tree");
      } else if (e.key === "6") {
        void this.setMode("timeline");
      } else if (e.key === "Escape") {
        this.searchResultsEl.addClass("hidden");
        this.scene3d?.setSearchHighlights([]);
      }
    };
    this.rootEl.tabIndex = 0;
    this.rootEl.addEventListener("keydown", this.keydownHandlerBound);

    // Sincronizar estado inmediato si el WebSocket conectó antes de montar esta pestaña diferida
    if (this.deps.client.connected) {
      this.onSeraphStatus(true, this.deps.client.lastDiagnostic);
    }

    // Pintado instantáneo desde bóveda local (t=0 ms, cero pantalla vacía) antes de hidratar en vivo desde SERAPH
    try {
      const projId0 = settings.selectedProjectId || "project-phi";
      const hideBoiler0 = settings.hideBoilerplateIndexNodes;
      this.graphData = this.deps.vaultReader.getGraphSnapshot(hideBoiler0);
      this.researchData = this.deps.vaultReader.getResearchTree(projId0);
      this.competencyData = this.deps.vaultReader.getCompetencyTree();
      this.timelineData = this.deps.vaultReader.getTimeline();
      this.scene3d.setData({
        graph: this.graphData,
        research: this.researchData,
        competencies: this.competencyData,
        timeline: this.timelineData,
      });
      this.updateHud();
    } catch {
      // Continuar con refreshData()
    }

    // La vista local está lista. La red no debe bloquear la recepción de órdenes.
    void this.refreshData().catch(() => this.onSeraphStatus(false));
  }

  async onClose(): Promise<void> {
    if (this.refreshDebounce !== null) {
      window.clearTimeout(this.refreshDebounce);
      this.refreshDebounce = null;
    }
    if (this.keydownHandlerBound) {
      this.rootEl.removeEventListener("keydown", this.keydownHandlerBound);
      this.keydownHandlerBound = null;
    }
    this.scene3d?.dispose();
    this.scene3d = null;
  }

  async setMode(mode: ArchiveViewMode, viewSeq?: number): Promise<void> {
    const clean = normalizeViewMode(mode);
    this.mode = clean;
    for (const [m, btn] of this.modeButtons.entries()) {
      btn.toggleClass("active", m === clean);
    }
    this.scene3d?.setMode(clean);
    this.updateHud();
    this.pushWorkspaceContext({view_seq: viewSeq});
  }

  private async applyFilteredTimelineAndActivate(viewSeq?: number): Promise<void> {
    if (this.seraphConnected) {
      try {
        const tl = await this.deps.client.getTimeline(this.timelineFilter);
        if (tl && Array.isArray(tl.items)) {
          this.timelineData = tl.items;
          this.scene3d?.setData({ timeline: this.timelineData });
        }
      } catch {
        // fallback a timeline local ya cargado
      }
    } else if (this.timelineFilter) {
      const localAll = this.deps.vaultReader.getTimeline();
      const pid = this.timelineFilter.project_id || "";
      const nid = this.timelineFilter.note_id || "";
      const dom = this.timelineFilter.domain || "";
      this.timelineData = localAll.filter((it) => {
        if (pid && it.id !== pid && it.project !== pid) return false;
        if (nid && it.id !== nid) return false;
        if (dom && it.domain !== dom) return false;
        return true;
      });
      this.scene3d?.setData({ timeline: this.timelineData });
    }
    await this.setMode("timeline", viewSeq);
  }

  private setInspectorOpen(open: boolean): void {
    this.inspectorOpen = open;
    this.inspectorDrawerEl?.toggleClass("collapsed", !open);
    if (open) this.renderInspector();
  }

  private toggleInspector(): void {
    this.setInspectorOpen(!this.inspectorOpen);
  }

  openInspector(tab: InspectorMode): void {
    this.inspectorMode = tab;
    for (const [k, b] of this.tabButtons.entries()) {
      b.toggleClass("active", k === tab);
    }
    this.setInspectorOpen(true);
  }

  private toggleActivityDrawer(force?: boolean): void {
    this.activityOpen = force !== undefined ? force : !this.activityOpen;
    this.activityDrawerEl?.toggleClass("collapsed", !this.activityOpen);
    if (this.activityOpen) this.renderActivityLog();
  }

  private toggleFullscreen(): void {
    this.isFullscreen = !this.isFullscreen;
    this.rootEl.toggleClass("seraph-fullscreen", this.isFullscreen);
    if (this.isFullscreen && document.fullscreenElement === null && this.rootEl.requestFullscreen) {
      void this.rootEl.requestFullscreen().catch(() => {});
    } else if (!this.isFullscreen && document.fullscreenElement) {
      void document.exitFullscreen().catch(() => {});
    }
  }

  private pushWorkspaceContext(ack: {view_seq?: number; focus_seq?: number; focus_state?: "selected" | "rendered"} = {}): void {
    const sel = this.findSelectedArchiveNode();
    this.deps.client.sendWorkspaceContext({
      mode: this.mode,
      scene: this.scene3d?.renderStatus(),
      ...ack,
      selected_id: this.selectedId,
      selected_title: sel?.title || "",
      selected_rel_path: sel?.rel_path || "",
      domain_filter: this.domainFilter,
      timeline_filter: this.mode === "timeline" ? this.timelineFilter : null,
      timeline_count: this.mode === "timeline" ? this.timelineData.length : undefined,
      project_id: this.deps.getSettings().selectedProjectId || "project-phi",
      quality: this.deps.getSettings().graphicsQuality || "balanced",
      client: "obsidian",
    });
  }

  private pushActivity(type: string, text: string, entityId?: string): void {
    this.activityLog.unshift({
      ts: new Date().toLocaleTimeString(),
      type,
      text,
      entityId,
    });
    if (this.activityLog.length > 60) this.activityLog.length = 60;
    if (this.activityOpen) this.renderActivityLog();
  }

  onSeraphStatus(connected: boolean, info?: string): void {
    this.seraphConnected = connected;
    this.connectionText = info || (connected ? "SERAPH sincronizado en vivo" : "Modo local Obsidian");
    if (this.statusPillEl) {
      this.statusPillEl.setText(connected ? "SERAPH En vivo" : "Modo local");
      this.statusPillEl.setAttr("title", this.connectionText);
      this.statusPillEl.toggleClass("online", connected);
      this.statusPillEl.toggleClass("offline", !connected);
    }
    this.scene3d?.setSeraphConnected(connected);
    this.pushActivity(connected ? "seraph.connected" : "seraph.disconnected", this.connectionText);
    if (this.inspectorOpen && (this.inspectorMode === "diagnostics" || this.inspectorMode === "eye")) {
      this.renderInspector();
    }
    this.updateHud();
  }

  onSeraphEvent(msg: ArchiveEventEnvelope): void {
    const p = msg.payload || {};
    const eid = msg.entity_id || String(p.note_id || p.milestone_id || p.project_id || "");

    if (msg.type === "hello") {
      this.pushActivity("seraph.connected", `Sincronizado con bóveda ${msg.vault_name || ""}`);
      this.pushWorkspaceContext();
      return;
    }

    if (msg.type === "note.open_requested") {
      this.pushActivity("note.open_requested", `Abriendo nota Markdown: ${String(p.title || p.rel_path || eid)}`, eid);
      return;
    }

    if (msg.type === "open_view") {
      const vid = String(p.view_id || "ophanim");
      const ctx = (p.context as Record<string, unknown>) || {};
      if (vid === "note" && typeof ctx.rel_path === "string") {
        void this.openNoteInObsidian(ctx.rel_path);
      } else {
        if (typeof ctx.project_id === "string" && ctx.project_id) {
          this.deps.getSettings().selectedProjectId = ctx.project_id;
        }
        if (typeof ctx.domain === "string") {
          this.domainFilter = ctx.domain;
          if (this.domainSelectEl) this.domainSelectEl.value = ctx.domain;
          this.scene3d?.setDomainFilter(ctx.domain);
        }
        const normMode = normalizeViewMode(vid);
        if (normMode === "timeline") {
          const rawFlt = (ctx.filter as Record<string, unknown>) || {};
          const cleanFlt: Record<string, string> = {};
          for (const k of ["project_id", "note_id", "domain", "entity_type", "relation", "date_from", "date_to", "status", "title"]) {
            const v = String(rawFlt[k] ?? ctx[k] ?? "").trim();
            if (v) cleanFlt[k] = v;
          }
          this.timelineFilter = Object.keys(cleanFlt).length > 0 ? cleanFlt : null;
          void this.applyFilteredTimelineAndActivate(msg.seq);
        } else {
          this.timelineFilter = null;
          void this.setMode(normMode, msg.seq);
          if (typeof ctx.focus_id === "string" && ctx.focus_id) {
            this.selectedId = ctx.focus_id;
            this.scene3d?.focusNode(ctx.focus_id);
          }
        }
      }
      this.pushActivity("open_view", `SERAPH abrió vista ${vid}`);
      return;
    }

    if (msg.type === "workspace.focus_requested") {
      const generation = ++this.focusGeneration;
      const ack = () => {
        if (!this.scene3d || generation !== this.focusGeneration) return;
        this.pushWorkspaceContext({focus_seq:msg.seq, focus_state:"selected"});
        this.scene3d.afterFocusRendered(() => {
          if (generation === this.focusGeneration && this.selectedId === (p.node_id || null))
            this.pushWorkspaceContext({focus_seq:msg.seq, focus_state:"rendered"});
        });
      };
      if (typeof p.mode === "string" && p.mode) {
        void this.setMode(normalizeViewMode(p.mode));
      }
      if (typeof p.node_id === "string" && p.node_id) {
        this.selectedId = p.node_id;
        const okFocus = this.scene3d?.focusNode(p.node_id);
        if (okFocus) { ack(); this.openInspector("node"); }
        if (!okFocus) {
          // Si la vista se acaba de montar, esperar hidratación y re-enfocar el nodo
          void this.refreshData().then(() => {
            if (generation===this.focusGeneration && this.selectedId===p.node_id && this.scene3d?.focusNode(p.node_id as string)) {
              ack();
              this.openInspector("node");
            }
          });
        }
      } else if (typeof p.domain === "string" && p.domain) {
        if (this.scene3d?.focusDomain(p.domain)) { this.selectedId=null; this.setInspectorOpen(false); ack(); }
      }
      this.pushActivity("workspace.focus_requested", `Enfoque 3D: ${String(p.title || p.target || "")}`, eid);
      return;
    }

    if (msg.type === "search.completed") {
      const hits = Array.isArray(p.hit_ids) ? (p.hit_ids as string[]) : [];
      this.scene3d?.setSearchHighlights(hits);
      this.pushActivity("search.completed", `Búsqueda «${String(p.query || "")}» (${hits.length} nodos)`, hits[0]);
      return;
    }

    if (msg.type === "graph.updated" && p.incremental) {
      this.scene3d?.applyIncrementalDelta({
        addedNodes: (p.added_nodes as ArchiveNode[]) || [],
        updatedNodes: (p.updated_nodes as ArchiveNode[]) || [],
        removedIds: (p.removed_ids as string[]) || [],
        addedEdges: (p.added_edges as Array<{ source: string; target: string; relation: string }>) || [],
      });
      this.pushActivity("graph.updated", "Grafo actualizado incrementalmente", eid);
      this.updateHud();
      return;
    }

    // Pulsos reales según tipo de evento verificable (Sección 4.6)
    if (msg.type === "note.created" || msg.type === "entity.created") {
      if (eid) this.scene3d?.triggerActivityPulse("create", [eid]);
      this.pushActivity(msg.type, `Nueva entidad: ${String(p.title || eid)}`, eid);
    } else if (msg.type === "note.updated" || msg.type === "entity.unlinked" || msg.type === "branch.pruned") {
      if (eid) this.scene3d?.triggerActivityPulse("update", [eid]);
      this.pushActivity(msg.type, String(p.title || eid || msg.type), eid);
      this.scheduleRefresh();
    } else if (msg.type === "entity.linked") {
      const ids = [String(p.source_id || ""), String(p.target_id || "")].filter(Boolean);
      this.scene3d?.triggerActivityPulse("link", ids);
      this.pushActivity(msg.type, `Relación ${String(p.relation || "")}: ${ids.join(" → ")}`, ids[0]);
    } else if (msg.type === "milestone.validated") {
      if (eid) this.scene3d?.triggerActivityPulse("validate", [eid]);
      this.pushActivity(msg.type, `Hito validado: ${eid}`, eid);
      this.scheduleRefresh();
    } else if (msg.type === "contradiction.registered" || msg.type === "milestone.reopened") {
      if (eid) this.scene3d?.triggerActivityPulse("contradiction", [eid]);
      this.pushActivity(msg.type, `${msg.type === "contradiction.registered" ? "Contradicción" : "Hito reabierto"}: ${eid}`, eid);
      this.scheduleRefresh();
    } else if (msg.type === "session.recorded") {
      if (eid) this.scene3d?.triggerActivityPulse("session", [eid]);
      this.pushActivity(msg.type, `Sesión registrada: ${eid}`, eid);
      this.scheduleRefresh();
    } else if (msg.type === "project.updated" || msg.type === "index.updated") {
      this.pushActivity(msg.type, `Actualización: ${msg.type}`, eid);
      this.scheduleRefresh();
    } else if (msg.type === "branch.expanded" || msg.type === "branch.restored") {
      if (eid) this.scene3d?.triggerActivityPulse("create", [eid]);
      this.pushActivity(msg.type, `${msg.type === "branch.expanded" ? "Rama expandida" : "Rama restaurada"}: ${eid}`, eid);
      this.scheduleRefresh();
    } else if (msg.type === "branch.archived" || msg.type === "epistemic.reviewed") {
      if (eid) this.scene3d?.triggerActivityPulse("contradiction", [eid]);
      this.pushActivity(msg.type, `${msg.type === "branch.archived" ? "Rama archivada (poda cognitiva)" : "Revisión epistemológica"}: ${eid}`, eid);
      this.scheduleRefresh();
    } else if (msg.type === "branch.reformulated" || msg.type === "transaction.applied" || msg.type === "transaction.rolled_back") {
      if (eid) this.scene3d?.triggerActivityPulse("update", [eid]);
      this.pushActivity(msg.type, `Transacción estructural (${msg.type}): ${eid}`, eid);
      this.scheduleRefresh();
    } else if (msg.type === "governor.profile_changed" || msg.type === "governor.resources_released") {
      const targetQ = String(p.ophanim_quality || "");
      if (targetQ === "eco" || targetQ === "balanced" || targetQ === "cinematic") {
        this.deps.getSettings().graphicsQuality = targetQ;
        if (this.qualitySelectEl) this.qualitySelectEl.value = targetQ;
        this.scene3d?.setQuality(targetQ);
      }
      const label = msg.type === "governor.profile_changed"
        ? `Perfil operativo: ${String(p.profile || "")} (calidad ${targetQ || "sin cambio"})`
        : `Recursos SERAPH liberados (${String(p.freed_mb ?? 0)} MB, calidad ${targetQ || "eco"})`;
      this.pushActivity(msg.type, label);
      this.updateHud();
    }
  }

  scheduleRefresh(): void {
    if (this.refreshDebounce !== null) window.clearTimeout(this.refreshDebounce);
    this.refreshDebounce = window.setTimeout(() => {
      this.refreshDebounce = null;
      void this.refreshData();
    }, 320);
  }

  async refreshData(): Promise<void> {
    if (this.refreshing) {
      this.refreshAgain=true;
      return this.refreshing;
    }
    this.refreshing=this.loadSnapshot();
    try { await this.refreshing; }
    finally {
      this.refreshing=null;
      if (this.refreshAgain && this.scene3d) {
        this.refreshAgain=false;
        this.scheduleRefresh();
      }
    }
  }

  private async loadSnapshot(): Promise<void> {
    const settings = this.deps.getSettings();
    const projectId = settings.selectedProjectId || "project-phi";
    const includeBoiler = !settings.hideBoilerplateIndexNodes;

    const online = await this.deps.client.checkHealth();
    if (online !== this.seraphConnected) {
      this.onSeraphStatus(online, this.deps.client.lastDiagnostic);
    }
    let dash: DashboardSummary | null = null;
    let graph: GraphSnapshot | null = null;
    let research: ResearchTreeData | null = null;
    let comp: CompetencyTreeData | null = null;
    let timeline: TimelineItem[] = [];

    if (online) {
      try {
        // El grafo es prioritario y puede llegar antes del resumen de la bóveda.
        graph = await this.deps.client.getGraph(includeBoiler);
        if (graph && this.scene3d && this.mode==="ophanim") {
          this.graphData=graph;
          this.scene3d.setData({graph});
          this.updateHud();
        }
        const [d, r, c, tl, evs] = await Promise.all([
          this.deps.client.getDashboard(),
          this.deps.client.getResearchTree(projectId),
          this.deps.client.getCompetencies(),
          this.deps.client.getTimeline(this.timelineFilter),
          this.activityLog.length ? null : this.deps.client.getRecentEvents(0, 25),
        ]);
        dash = d;
        if (!graph) graph = await this.deps.client.getGraph(includeBoiler);
        research = r;
        comp = c;
        timeline = tl?.items ?? [];
        if (evs?.events?.length && this.activityLog.length === 0) {
          for (const e of [...evs.events].reverse()) {
            this.activityLog.push({
              ts: e.ts_utc ? new Date(e.ts_utc).toLocaleTimeString() : "",
              type: e.type,
              text: e.entity_id ? `${e.type} · ${e.entity_id}` : e.type,
              entityId: e.entity_id,
            });
          }
        }
      } catch {
        // Fallback automático al lector nativo de la bóveda
      }
    }

    if (!this.scene3d) return;
    if (!dash) dash = await this.deps.vaultReader.getDashboardSummary();
    if (!graph) graph = this.deps.vaultReader.getGraphSnapshot(!includeBoiler);
    if (!research) research = this.deps.vaultReader.getResearchTree(projectId);
    if (!comp) comp = this.deps.vaultReader.getCompetencyTree();
    if (!timeline.length) timeline = this.deps.vaultReader.getTimeline();

    this.dashboardData = dash;
    this.graphData = graph;
    this.researchData = research;
    this.competencyData = comp;
    this.timelineData = timeline;

    if (dash) this.populateProjectDropdown(dash, projectId);

    this.scene3d?.setData({
      graph: this.graphData,
      research: this.researchData,
      competencies: this.competencyData,
      timeline: this.timelineData,
    });
    this.updateHud();
    if (this.inspectorOpen) this.renderInspector();
    if (this.activityOpen) this.renderActivityLog();
  }

  private populateProjectDropdown(dash: DashboardSummary, currentId: string): void {
    const all = [...dash.active_research, ...dash.active_projects];
    if (!all.length || !this.projectSelectEl) return;
    const prev = this.projectSelectEl.value || currentId;
    this.projectSelectEl.empty();
    for (const p of all) {
      const pct = p.progress.progress_pct !== null ? ` (${p.progress.progress_pct}%)` : "";
      this.projectSelectEl.createEl("option", { value: p.project_id, text: `${p.title}${pct}` });
    }
    if (all.some((p) => p.project_id === prev)) {
      this.projectSelectEl.value = prev;
    }
  }

  private updateHud(): void {
    if (!this.hudPillEl) return;
    const dash = this.dashboardData;
    const nodesN = this.graphData?.node_count ?? dash?.graph_stats.substantive_nodes ?? 0;
    const edgesN = this.graphData?.edge_count ?? dash?.graph_stats.relations ?? 0;
    const resN = dash?.active_research.length ?? 0;
    const primaryRes =
      this.researchData && this.researchData.progress.total_milestones > 0
        ? this.researchData.progress
        : dash?.active_research.find((r) => r.progress.total_milestones > 0)?.progress ?? this.researchData?.progress;
    const valMs = primaryRes?.validated_milestones ?? 0;
    const totMs = primaryRes?.total_milestones ?? 0;
    const ctrN = dash?.contradictions.length ?? 0;
    const fpsTxt = this.lastPerf ? ` · ${this.lastPerf.fps} FPS` : "";
    const syncLabel = this.seraphConnected ? "Live" : "Local";
    if (this.mode === "timeline" && this.timelineFilter) {
      const scope = this.timelineFilter.title || this.timelineFilter.project_id || this.timelineFilter.domain || "Filtro activo";
      this.hudPillEl.setText(
        `Cronología filtrada: ${scope.slice(0, 36)} · ${this.timelineData.length} eventos · ${syncLabel}${fpsTxt}`
      );
    } else {
      this.hudPillEl.setText(
        `${nodesN} entidades · ${edgesN} enlaces · ${syncLabel}${fpsTxt}`
      );
    }
    this.hudPillEl.title = `${resN} investigaciones · ${valMs}/${totMs} hitos · ${ctrN} contradicciones`;
    this.hudPillEl.toggleClass("local", !this.seraphConnected);
  }

  private async handleSearchInput(): Promise<void> {
    const q = this.searchInputEl.value.trim();
    this.searchResultsEl.empty();
    if (!q) {
      this.searchResultsEl.addClass("hidden");
      this.scene3d?.setSearchHighlights([]);
      return;
    }
    this.searchResultsEl.removeClass("hidden");

    if (this.seraphConnected) {
      const filters = this.domainFilter !== "all" ? { domain: this.domainFilter } : undefined;
      const hybrid = await this.deps.client.searchHybrid(q, filters);
      if (hybrid?.results?.length) {
        this.scene3d?.setSearchHighlights(hybrid.results.slice(0, 6).map((r) => r.note_id));
        for (const r of hybrid.results.slice(0, 10)) {
          const row = this.searchResultsEl.createDiv({ cls: "seraph-search-item" });
          row.createDiv({ cls: "seraph-search-item-title", text: r.title });
          row.createDiv({
            cls: "seraph-search-item-meta",
            text: `${r.domain} · ${r.entity_type} · ${r.hybrid_score.toFixed(2)}`,
          });
          row.addEventListener("click", () => {
            this.searchResultsEl.addClass("hidden");
            this.focusAndInspect(r.note_id, r.rel_path);
          });
        }
        return;
      }
    }

    const local = this.deps.vaultReader.localSearch(q);
    this.scene3d?.setSearchHighlights(local.slice(0, 6).map((n) => n.id));
    if (!local.length) {
      this.searchResultsEl.createDiv({ cls: "seraph-muted", text: "Sin coincidencias en la bóveda." });
      return;
    }
    for (const nd of local.slice(0, 10)) {
      const row = this.searchResultsEl.createDiv({ cls: "seraph-search-item" });
      row.createDiv({ cls: "seraph-search-item-title", text: nd.title });
      row.createDiv({ cls: "seraph-search-item-meta", text: `${nd.domain} · ${nd.entity_type}` });
      row.addEventListener("click", () => {
        this.searchResultsEl.addClass("hidden");
        this.focusAndInspect(nd.id, nd.rel_path);
      });
    }
  }

  private focusAndInspect(id: string, relPath?: string): void {
    this.selectedId = id;
    const focused = this.scene3d?.focusNode(id);
    this.openInspector("node");
    this.pushWorkspaceContext();
    if (!focused && relPath) {
      void this.openNoteInObsidian(relPath);
    }
  }

  private async openNoteInObsidian(relPath: string): Promise<void> {
    const file = this.app.vault.getAbstractFileByPath(relPath);
    if (file instanceof TFile) {
      // Abrir en pestaña nueva o reutilizar existente para preservar la vista Ophanim
      let existingLeaf: WorkspaceLeaf | null = null;
      this.app.workspace.iterateAllLeaves((l) => {
        if (existingLeaf) return;
        const v = l.view as { file?: TFile };
        if (l.view?.getViewType?.() === "markdown" && v.file?.path === file.path) {
          existingLeaf = l;
        }
      });
      const leaf = existingLeaf || this.app.workspace.getLeaf("tab");
      if (!existingLeaf) {
        await leaf.openFile(file, { active: true });
      }
      this.app.workspace.revealLeaf(leaf);
      this.app.workspace.setActiveLeaf(leaf, { focus: true });
    } else {
      new Notice(`Nota no encontrada en bóveda: ${relPath}`);
    }
  }

  private renderActivityLog(): void {
    if (!this.activityBodyEl) return;
    this.activityBodyEl.empty();
    if (!this.activityLog.length) {
      this.activityBodyEl.createDiv({ cls: "seraph-muted", text: "Sin eventos registrados todavía en esta sesión." });
      return;
    }
    for (const item of this.activityLog.slice(0, 40)) {
      const row = this.activityBodyEl.createDiv({ cls: "seraph-act-row" });
      row.createSpan({ cls: "seraph-act-time", text: item.ts || "—" });
      row.createSpan({ cls: "seraph-act-type", text: item.type });
      row.createSpan({ cls: "seraph-act-text", text: item.text });
      if (item.entityId) {
        row.addClass("clickable");
        row.addEventListener("click", () => this.focusAndInspect(item.entityId!));
      }
    }
  }

  private renderInspector(): void {
    if (!this.inspectorBodyEl) return;
    this.inspectorBodyEl.empty();
    if (this.inspectorMode === "eye") {
      this.renderSeraphEyePanel();
    } else if (this.inspectorMode === "node") {
      this.renderEntityInspector();
    } else if (this.inspectorMode === "actions") {
      this.renderActionsPanel();
    } else {
      this.renderDiagnosticsPanel();
    }
  }

  /** Sección 4.1 — Estado cognitivo global al seleccionar SERAPH EYE */
  private renderSeraphEyePanel(): void {
    const dash = this.dashboardData;
    const head = this.inspectorBodyEl.createDiv({ cls: "seraph-card" });
    head.createDiv({ cls: "seraph-card-h", text: "SERAPH EYE · Estado Cognitivo Global" });
    head.createDiv({ cls: "seraph-meta-line", text: `Conexión: ${this.connectionText}` });
    if (dash?.last_sync_utc) {
      head.createDiv({ cls: "seraph-meta-line", text: `Última sync: ${new Date(dash.last_sync_utc).toLocaleTimeString()}` });
    }
    if (dash?.embeddings?.active_model) {
      head.createDiv({ cls: "seraph-meta-line", text: `Motor semántico: ${dash.embeddings.active_model}` });
    }

    if (!dash) return;

    // Filtro rápido por los 10 estados independientes (Sección 25)
    const stCard = this.inspectorBodyEl.createDiv({ cls: "seraph-card" });
    stCard.createDiv({ cls: "seraph-card-h", text: "Filtro por estado independiente" });
    const chipRow = stCard.createDiv({ cls: "seraph-badge-row" });
    for (const [stKey, stLabel] of INDEPENDENT_STATE_FILTERS) {
      const chip = chipRow.createEl("button", {
        cls: `seraph-state-chip ${this.stateFilter === stKey ? "active" : ""}`,
        text: stLabel,
      });
      chip.addEventListener("click", () => {
        this.stateFilter = stKey;
        this.scene3d?.setStateFilter(stKey);
        this.renderInspector();
      });
    }

    // Guía anti-dispersión y enfoque (Sección 25 — sin porcentaje global de conocimiento)
    if (dash.focus_guidance) {
      const fg = dash.focus_guidance;
      const fgCard = this.inspectorBodyEl.createDiv({ cls: "seraph-card" });
      fgCard.createDiv({ cls: "seraph-card-h", text: "Priorización y enfoque" });
      fgCard.createDiv({ cls: "seraph-meta-line", text: fg.recommendation });
      if (fg.high_leverage_prerequisites?.length) {
        fgCard.createDiv({
          cls: "seraph-muted-xs",
          text: `Prerrequisitos clave: ${fg.high_leverage_prerequisites.slice(0, 3).map((b) => b.title).join(" · ")}`,
        });
      }
      if (fg.suspended_items?.length) {
        fgCard.createDiv({
          cls: "seraph-muted-xs",
          text: `Suspendidos (${fg.suspended_items.length}): ${fg.suspended_items.slice(0, 3).map((s) => s.title).join(", ")}`,
        });
      }
    }

    // Mapa de los 12 macro-dominios cognitivos (Sección 24)
    if (dash.macro_domains?.length) {
      const domCard = this.inspectorBodyEl.createDiv({ cls: "seraph-card" });
      domCard.createDiv({ cls: "seraph-card-h", text: "12 Macro-Dominios Cognitivos" });
      for (const md of dash.macro_domains) {
        const row = domCard.createDiv({ cls: "seraph-list-item" });
        const dot = row.createSpan({ text: md.pending_development ? "◌" : "●" });
        dot.style.color = md.color;
        row.createSpan({ cls: "seraph-item-title", text: md.label });
        row.createSpan({
          cls: "seraph-badge",
          text: md.pending_development
            ? "Pendiente"
            : `${md.primary_documents}${md.interdisciplinary_links ? ` +${md.interdisciplinary_links}↔` : ""}`,
        });
        row.addEventListener("click", () => {
          this.domainFilter = md.id;
          if (this.domainSelectEl) this.domainSelectEl.value = md.id;
          this.scene3d?.setDomainFilter(md.id);
          this.pushWorkspaceContext();
        });
      }
    }

    // Investigaciones activas
    const resCard = this.inspectorBodyEl.createDiv({ cls: "seraph-card" });
    resCard.createDiv({ cls: "seraph-card-h", text: `Investigaciones activas (${dash.active_research.length})` });
    for (const p of dash.active_research) {
      const wrap = resCard.createDiv({ cls: "seraph-proj-item" });
      const top = wrap.createDiv({ cls: "seraph-proj-top" });
      top.createSpan({ cls: "seraph-item-title", text: p.title });
      top.createSpan({
        cls: "seraph-badge",
        text: p.progress.progress_pct !== null ? `${p.progress.progress_pct}%` : "Sin ruta",
      });
      const bar = wrap.createDiv({ cls: "seraph-progress-track" });
      bar.createDiv({ cls: "seraph-progress-fill" }).style.width = `${p.progress.progress_pct ?? 0}%`;
      wrap.createDiv({
        cls: "seraph-muted-xs",
        text: `${p.progress.validated_milestones}/${p.progress.total_milestones} hitos validados · ${p.contradictions_count} contradicciones`,
      });
      wrap.addEventListener("click", () => this.focusAndInspect(p.project_id, p.rel_path));
    }

    // Contradicciones y preguntas abiertas
    const ctrCard = this.inspectorBodyEl.createDiv({ cls: "seraph-card" });
    ctrCard.createDiv({ cls: "seraph-card-h", text: `Contradicciones y preguntas (${dash.contradictions.length})` });
    if (!dash.contradictions.length) {
      ctrCard.createDiv({ cls: "seraph-muted", text: "Sin contradicciones registradas." });
    } else {
      for (const c of dash.contradictions.slice(0, 6)) {
        const row = ctrCard.createDiv({ cls: "seraph-list-item" });
        row.createSpan({ text: c.entity_type === "contradiction" ? "⚡" : "?" }).style.color =
          c.entity_type === "contradiction" ? "#EF4444" : "#FBBF24";
        row.createSpan({ cls: "seraph-item-title", text: c.title });
        row.addEventListener("click", () => this.focusAndInspect(c.note_id, c.rel_path));
      }
    }

    // Tareas pendientes reales
    const tCard = this.inspectorBodyEl.createDiv({ cls: "seraph-card" });
    tCard.createDiv({ cls: "seraph-card-h", text: `Tareas pendientes (${dash.priority_tasks.length})` });
    if (!dash.priority_tasks.length) {
      tCard.createDiv({ cls: "seraph-muted", text: "Sin tareas pendientes [ ] detectadas." });
    } else {
      for (const t of dash.priority_tasks.slice(0, 7)) {
        const row = tCard.createDiv({ cls: "seraph-list-item" });
        row.createSpan({ cls: "seraph-item-title", text: t.text });
        row.addEventListener("click", () => void this.openNoteInObsidian(t.rel_path));
      }
    }

    // Sesiones recientes y documentos
    const memCard = this.inspectorBodyEl.createDiv({ cls: "seraph-card" });
    memCard.createDiv({ cls: "seraph-card-h", text: "Memoria reciente y actividad" });
    const recent = [...dash.recent_sessions.slice(0, 3), ...dash.recent_documents.slice(0, 5)];
    for (const r of recent) {
      const row = memCard.createDiv({ cls: "seraph-list-item" });
      row.createSpan({ cls: "seraph-item-title", text: r.title });
      row.createSpan({ cls: "seraph-badge", text: r.updated || "" });
      row.addEventListener("click", () => this.focusAndInspect(r.note_id, r.rel_path));
    }
  }

  private renderEntityInspector(): void {
    const nd = this.findSelectedArchiveNode();
    if (!nd) {
      this.renderSeraphEyePanel();
      return;
    }

    const card = this.inspectorBodyEl.createDiv({ cls: "seraph-card" });
    const meta = DOMAIN_META[nd.domain] ?? DOMAIN_META[resolveMacroDomain(nd.domain)] ?? DOMAIN_META.system;
    const effStatus = (nd.project_state || nd.learning_state || nd.status || "pending").toLowerCase();
    const vis = STATUS_VISUALS[effStatus] ?? STATUS_VISUALS[(nd.status || "").toLowerCase()] ?? STATUS_VISUALS.pending;

    card.createDiv({ cls: "seraph-card-h", text: nd.title });
    const badges = card.createDiv({ cls: "seraph-badge-row" });
    const dB = badges.createSpan({ cls: "seraph-badge", text: meta.label });
    dB.style.borderColor = meta.color;
    dB.style.color = meta.color;
    badges.createSpan({ cls: "seraph-badge", text: nd.entity_type });
    const sB = badges.createSpan({ cls: "seraph-badge", text: `${vis.symbol} ${vis.label}` });
    sB.style.color = vis.color;

    if (nd.secondary_domains?.length) {
      const secRow = card.createDiv({ cls: "seraph-badge-row" });
      secRow.createSpan({ cls: "seraph-muted-xs", text: "Transversal:" });
      for (const sd of nd.secondary_domains) {
        const sm = DOMAIN_META[sd] ?? DOMAIN_META[resolveMacroDomain(sd)];
        const b = secRow.createSpan({ cls: "seraph-badge", text: sm?.label ?? sd });
        if (sm?.color) b.style.borderColor = `${sm.color}88`;
      }
    }

    card.createDiv({ cls: "seraph-meta-line", text: `ID: ${nd.id}` });
    card.createDiv({ cls: "seraph-meta-line", text: `Ruta: ${nd.rel_path}` });
    if (nd.learning_state) {
      const lv = STATUS_VISUALS[nd.learning_state]?.label ?? nd.learning_state;
      card.createDiv({ cls: "seraph-meta-line", text: `Estado de aprendizaje: ${lv}` });
    }
    if (nd.project_state) {
      const pv = STATUS_VISUALS[nd.project_state]?.label ?? nd.project_state;
      card.createDiv({ cls: "seraph-meta-line", text: `Estado de proyecto: ${pv}` });
    }
    if (nd.hypothesis_state) {
      card.createDiv({ cls: "seraph-meta-line", text: `Estado de hipótesis: ${nd.hypothesis_state}` });
    }
    card.createDiv({ cls: "seraph-meta-line", text: `Estado epistémico: ${nd.epistemic_status}` });
    if (nd.epistemic_outcome) {
      const eov = EPISTEMIC_OUTCOME_VISUALS[nd.epistemic_outcome];
      card.createDiv({
        cls: "seraph-meta-line",
        text: `Evaluación epistemológica: ${eov ? `${eov.symbol} ${eov.label}` : nd.epistemic_outcome}`,
      });
    }
    card.createDiv({ cls: "seraph-meta-line", text: `Validado: ${nd.validated ? "Sí (con evidencia)" : "No"} · Origen: ${nd.provenance || "no declarado"}` });
    if (nd.updated) card.createDiv({ cls: "seraph-meta-line", text: `Modificado: ${nd.updated}` });
    if (nd.evidence?.length) {
      card.createDiv({ cls: "seraph-meta-line", text: `Evidencias: ${nd.evidence.join(" · ")}` });
    }
    if (nd.excerpt) {
      card.createDiv({ cls: "seraph-excerpt", text: nd.excerpt });
    }

    const actions = card.createDiv({ cls: "seraph-btn-row" });
    const openBtn = actions.createEl("button", { cls: "seraph-btn primary", text: "Abrir nota" });
    openBtn.addEventListener("click", () => void this.openNoteInObsidian(nd.rel_path));
    const focusBtn = actions.createEl("button", { cls: "seraph-btn", text: "Enfocar 3D" });
    focusBtn.addEventListener("click", () => this.scene3d?.focusNode(nd.id));

    if (nd.entity_type === "milestone" && nd.validated && this.seraphConnected) {
      const reopenBtn = actions.createEl("button", { cls: "seraph-btn", text: "Reabrir hito" });
      reopenBtn.addEventListener("click", async () => {
        const res = await this.deps.client.reopenMilestone(nd.id, "Reabierto desde Ophanim 3D");
        if (res?.ok) {
          new Notice(`Hito ${nd.id} reabierto.`);
          await this.refreshData();
        }
      });
    }

    // Relaciones verificadas vs IA propuestas
    const edges = (this.graphData?.edges ?? []).filter((e) => e.source === nd.id || e.target === nd.id);
    const relCard = this.inspectorBodyEl.createDiv({ cls: "seraph-card" });
    relCard.createDiv({ cls: "seraph-card-h", text: `Relaciones explícitas (${edges.length})` });
    if (!edges.length) {
      relCard.createDiv({ cls: "seraph-muted", text: "Sin relaciones declaradas." });
    } else {
      for (const e of edges.slice(0, 20)) {
        const other = e.source === nd.id ? e.target : e.source;
        const dir = e.source === nd.id ? "→" : "←";
        const row = relCard.createDiv({ cls: "seraph-list-item" });
        row.createSpan({ cls: "seraph-item-title", text: `${e.relation} ${dir} ${other}` });
        row.createSpan({
          cls: `seraph-badge ${e.ai_proposed ? "warn" : ""}`,
          text: e.ai_proposed ? "Propuesta IA" : "Verificada",
        });
        row.addEventListener("click", () => this.focusAndInspect(other));
      }
    }
  }

  private findSelectedArchiveNode(): ArchiveNode | null {
    if (!this.selectedId) return null;
    const fromGraph = this.graphData?.nodes.find((n) => n.id === this.selectedId);
    if (fromGraph) return fromGraph;
    const ms = this.researchData?.nodes.find((m) => m.id === this.selectedId);
    if (ms) {
      return {
        id: ms.id,
        rel_path: ms.rel_path,
        title: ms.title,
        entity_type: "milestone",
        domain: "research",
        color: "#FBBF24",
        status: ms.status,
        epistemic_status: ms.validated ? "verified" : "working-hypothesis",
        validated: ms.validated,
        degree: ms.dependencies.length,
        evidence: ms.evidence,
        dependencies: ms.dependencies,
      };
    }
    const comp = this.competencyData?.nodes.find((c) => c.id === this.selectedId);
    if (comp) {
      return {
        id: comp.id,
        rel_path: comp.rel_path,
        title: comp.title,
        entity_type: "competency",
        domain: comp.domain,
        color: DOMAIN_META[comp.domain]?.color ?? "#F472B6",
        status: comp.status,
        epistemic_status: comp.acquired ? "verified" : "pending-validation",
        validated: comp.acquired,
        degree: comp.prerequisites.length,
        evidence: comp.evidence,
        prerequisites: comp.prerequisites,
      };
    }
    return null;
  }

  private renderActionsPanel(): void {
    const noteCard = this.inspectorBodyEl.createDiv({ cls: "seraph-card" });
    noteCard.createDiv({ cls: "seraph-card-h", text: "Crear entidad documental" });
    const nTitle = noteCard.createEl("input", { cls: "seraph-input", placeholder: "Título de la entidad" });
    const nType = noteCard.createEl("select", { cls: "seraph-select full" });
    for (const t of ["concept", "equation", "theorem", "hypothesis", "experiment", "document", "study-session", "decision"]) {
      nType.createEl("option", { value: t, text: t });
    }
    const nDom = noteCard.createEl("select", { cls: "seraph-select full" });
    for (const md of MACRO_DOMAIN_LIST) {
      nDom.createEl("option", { value: md.id, text: md.label });
    }
    const nBody = noteCard.createEl("textarea", { cls: "seraph-textarea", placeholder: "Contenido o formulación…" });
    const nBtn = noteCard.createEl("button", { cls: "seraph-btn primary full", text: "Crear entidad" });
    nBtn.addEventListener("click", async () => {
      const title = nTitle.value.trim();
      if (!title) return;
      if (this.seraphConnected) {
        const res = await this.deps.client.createNote({
          title,
          entity_type: nType.value,
          domain: nDom.value,
          body: nBody.value.trim() || `# ${title}\n`,
          provenance: "user_stated",
        });
        if (res?.ok) {
          new Notice(`Entidad creada vía SERAPH: ${String(res.rel_path || title)}`);
          nTitle.value = "";
          nBody.value = "";
          await this.refreshData();
          return;
        }
      }
      const folderMap: Record<string, string> = {
        physics: "02_Physics",
        mathematics: "03_Mathematics",
        astronomy: "02_Physics/Astronomy & Astrophysics",
        photonics: "02_Physics/Optics & Photonics",
        engineering: "04_Engineering",
        electronics: "04_Engineering/Electronics & Embedded",
        computing: "04_Engineering/Computing",
        ai: "04_Engineering/AI & ML",
        "emerging-tech": "05_Research/Emerging & Neuroscience",
        research: "05_Research",
        "research-projects": "05_Research",
        projects: "06_Projects",
        academic: "07_Academic",
        library: "08_Library",
        "library-memory": "08_Library",
        "cognitive-memory": "09_Cognitive Memory",
        system: "01_Inbox",
      };
      const safeName = title.replace(/[\\/:*?"<>|]/g, "-");
      const relPath = `${folderMap[nDom.value] || "01_Inbox"}/${safeName}.md`;
      const today = new Date().toISOString().slice(0, 10);
      const id = `note-${safeName.toLowerCase().replace(/[^a-z0-9]+/g, "-")}-${Date.now().toString(36)}`;
      await this.app.vault.create(
        relPath,
        `---\nid: ${id}\ntitle: ${title}\ntype: ${nType.value}\ndomain: ${nDom.value}\nstatus: pending\nepistemic_status: exploratory\nvalidated: false\nprovenance: user_stated\ncreated: ${today}\nupdated: ${today}\n---\n\n# ${title}\n\n${nBody.value.trim()}\n`
      );
      new Notice(`Nota creada localmente: ${relPath}`);
      nTitle.value = "";
      nBody.value = "";
      await this.refreshData();
    });

    const relCard = this.inspectorBodyEl.createDiv({ cls: "seraph-card" });
    relCard.createDiv({ cls: "seraph-card-h", text: "Enlazar entidades semánticas" });
    const rSrc = relCard.createEl("input", { cls: "seraph-input", placeholder: "ID origen", value: this.selectedId || "" });
    const rRel = relCard.createEl("select", { cls: "seraph-select full" });
    for (const r of RELATION_OPTIONS) rRel.createEl("option", { value: r, text: r });
    const rDst = relCard.createEl("input", { cls: "seraph-input", placeholder: "ID destino" });
    const rJust = relCard.createEl("input", { cls: "seraph-input", placeholder: "Justificación científica" });
    const rBtn = relCard.createEl("button", { cls: "seraph-btn full", text: "Crear filamento verificado" });
    rBtn.addEventListener("click", async () => {
      if (!rSrc.value.trim() || !rDst.value.trim()) return;
      if (!this.seraphConnected) {
        new Notice("Inicia SERAPH Runtime para registrar relaciones con validación de grafo.");
        return;
      }
      const res = await this.deps.client.linkEntities({
        source_id: rSrc.value.trim(),
        target_id: rDst.value.trim(),
        relation: rRel.value,
        justification: rJust.value.trim(),
        ai_proposed: false,
        verified: true,
      });
      if (res?.ok) {
        new Notice("Relación semántica creada.");
        rDst.value = "";
        rJust.value = "";
        await this.refreshData();
      }
    });

    const rlCard = this.inspectorBodyEl.createDiv({ cls: "seraph-card" });
    rlCard.createDiv({ cls: "seraph-card-h", text: "Abrir nueva línea de investigación" });
    const rlTopic = rlCard.createEl("input", { cls: "seraph-input", placeholder: "Ej. Gravedad cuántica" });
    const rlState = rlCard.createEl("select", { cls: "seraph-select full" });
    rlState.createEl("option", { value: "exploratory-interest", text: "Interés exploratorio" });
    rlState.createEl("option", { value: "active-research", text: "Investigación activa" });
    rlState.createEl("option", { value: "pending-study", text: "Pendiente de estudio" });
    const rlBtn = rlCard.createEl("button", { cls: "seraph-btn primary full", text: "Crear línea en Neural Archive" });
    rlBtn.addEventListener("click", async () => {
      const topic = rlTopic.value.trim();
      if (!topic) return;
      if (!this.seraphConnected) {
        new Notice("Conecta SERAPH Runtime para crear líneas con sincronización completa.");
        return;
      }
      const res = await this.deps.client.createResearchLine({
        topic,
        domain: "research",
        status: rlState.value,
      });
      if (res?.ok) {
        new Notice(`Línea abierta: ${String(res.title || topic)}`);
        rlTopic.value = "";
        await this.refreshData();
      }
    });
  }

  private renderDiagnosticsPanel(): void {
    const diag = this.deps.client.getDiagnostic();
    const s = this.deps.getSettings();
    const card = this.inspectorBodyEl.createDiv({ cls: "seraph-card" });
    card.createDiv({ cls: "seraph-card-h", text: "Sincronización y diagnóstico real" });
    const rhythm = card.createEl("label",{text:"Latido ambiental (segundos) "});
    const interval = rhythm.createEl("input",{type:"number",attr:{min:"1.5", max:"6", step:"0.25"}});
    const options = s as typeof s & {beatSeconds?:number};
    interval.value = String(options.beatSeconds ?? 2.5);
    interval.onchange=async () => {
      if (!interval.checkValidity() || !interval.value) return;
      options.beatSeconds=Number(interval.value);
      this.scene3d?.setBeatSeconds(options.beatSeconds);
      await this.deps.saveSettings();
    };
    card.createDiv({ cls: "seraph-meta-line", text: `Estado: ${diag.connected ? "Conectado" : "Desconectado"}` });
    card.createDiv({ cls: "seraph-meta-line", text: `Detalle: ${diag.reason}` });
    card.createDiv({ cls: "seraph-meta-line", text: `Token local hallado: ${diag.tokenFound ? "Sí" : "No"}` });
    card.createDiv({ cls: "seraph-meta-line", text: `HTTP: ${diag.httpUrl}` });
    card.createDiv({ cls: "seraph-meta-line", text: `Secuencia de eventos: #${diag.lastSeq}` });
    if (this.lastPerf) {
      card.createDiv({
        cls: "seraph-meta-line",
        text: `WebGL 3D: ${this.lastPerf.fps} FPS · ${this.lastPerf.drawCalls} draw calls · ${this.lastPerf.renderedNodes}/${this.lastPerf.totalNodes} nodos`,
      });
    }

    const row = card.createDiv({ cls: "seraph-btn-row" });
    const recBtn = row.createEl("button", { cls: "seraph-btn primary", text: "Reconectar" });
    recBtn.addEventListener("click", async () => {
      this.deps.client.connectWebSocket();
      await this.refreshData();
    });
    const syncBtn = row.createEl("button", { cls: "seraph-btn", text: "Reindexar" });
    syncBtn.addEventListener("click", async () => {
      await this.deps.client.syncVault(true);
      await this.refreshData();
      new Notice("Índice de Neural Archive sincronizado.");
    });

    const optCard = this.inspectorBodyEl.createDiv({ cls: "seraph-card" });
    optCard.createDiv({ cls: "seraph-card-h", text: "Preferencias rápidas del visor 3D" });

    const mkToggle = (label: string, val: boolean, onChange: (next: boolean) => void) => {
      const l = optCard.createEl("label", { cls: "seraph-check-row" });
      const cb = l.createEl("input", { type: "checkbox" });
      cb.checked = val;
      l.createSpan({ text: label });
      cb.addEventListener("change", () => onChange(cb.checked));
    };

    mkToggle("Animaciones reducidas", s.reducedMotion, async (v) => {
      s.reducedMotion = v;
      await this.deps.saveSettings();
      this.scene3d?.setReducedMotion(v);
    });
    mkToggle("Mostrar etiquetas 3D anti-colisión", s.showLabels, async (v) => {
      s.showLabels = v;
      await this.deps.saveSettings();
      this.scene3d?.setShowLabels(v);
    });
    mkToggle("Ocultar nodos Índice / .base", s.hideBoilerplateIndexNodes, async (v) => {
      s.hideBoilerplateIndexNodes = v;
      await this.deps.saveSettings();
      await this.refreshData();
    });
  }
}
