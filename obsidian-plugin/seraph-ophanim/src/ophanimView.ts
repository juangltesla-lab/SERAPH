import { ItemView, Notice, TFile, WorkspaceLeaf } from "obsidian";
import { OphanimCanvas } from "./ophanimCanvas";
import type { SeraphArchiveClient, SeraphEventMessage } from "./seraphClient";
import {
  ArchiveEdge,
  ArchiveNode,
  ArchiveViewMode,
  CompetencyTreeData,
  DashboardSummary,
  DOMAIN_META,
  GraphSnapshot,
  InspectorTab,
  OphanimPluginSettings,
  RELATION_OPTIONS,
  ResearchTreeData,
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
  private canvas: OphanimCanvas | null = null;
  private mode: ArchiveViewMode = "ophanim";
  private rightTab: InspectorTab = "dashboard";
  private domainFilter = "all";
  private selectedId: string | null = null;

  private dashboardData: DashboardSummary | null = null;
  private graphData: GraphSnapshot | null = null;
  private researchData: ResearchTreeData | null = null;
  private competencyData: CompetencyTreeData | null = null;
  private timelineData: TimelineItem[] = [];

  private seraphConnected = false;
  private connectionText = "Modo local Obsidian";
  private eventLog: string[] = [];

  private statusPillEl!: HTMLElement;
  private hudStatsEl!: HTMLElement;
  private rightBodyEl!: HTMLElement;
  private searchResultsEl!: HTMLElement;
  private searchInputEl!: HTMLInputElement;
  private projectSelectEl!: HTMLSelectElement;
  private modeButtons: Map<ArchiveViewMode, HTMLButtonElement> = new Map();
  private tabButtons: Map<InspectorTab, HTMLButtonElement> = new Map();
  private refreshDebounce: number | null = null;

  constructor(leaf: WorkspaceLeaf, private deps: OphanimHostDeps) {
    super(leaf);
  }

  getViewType(): string {
    return VIEW_TYPE_OPHANIM;
  }

  getDisplayText(): string {
    return "SERAPH Neural Archive — Ophanim";
  }

  getIcon(): string {
    return "eye";
  }

  async onOpen(): Promise<void> {
    const root = this.contentEl;
    root.empty();
    root.addClass("seraph-ophanim-root");

    // 1. Barra superior
    const header = root.createDiv({ cls: "seraph-header" });
    const brandRow = header.createDiv({ cls: "seraph-brand-row" });
    const brandLeft = brandRow.createDiv({ cls: "seraph-brand-left" });
    brandLeft.createSpan({ cls: "seraph-eye-badge", text: "◉" });
    const titles = brandLeft.createDiv();
    titles.createDiv({ cls: "seraph-title", text: "OPHANIM · SERAPH Neural Archive" });
    titles.createDiv({
      cls: "seraph-subtitle",
      text: "Segundo cerebro científico, tecnológico, académico y personal",
    });

    const brandRight = brandRow.createDiv({ cls: "seraph-brand-right" });
    this.statusPillEl = brandRight.createSpan({ cls: "seraph-status-pill offline", text: this.connectionText });
    const syncBtn = brandRight.createEl("button", { cls: "seraph-btn", text: "Sincronizar" });
    syncBtn.addEventListener("click", () => void this.handleSyncClick());

    // 2. Barra de modos + filtros + buscador universal
    const toolbar = header.createDiv({ cls: "seraph-toolbar" });
    const modesGroup = toolbar.createDiv({ cls: "seraph-modes" });
    const modes: Array<[ArchiveViewMode, string]> = [
      ["ophanim", "Ophanim"],
      ["graph", "Knowledge Graph"],
      ["research-tree", "Research Tree"],
      ["competency-tree", "Competencias"],
      ["timeline", "Timeline"],
    ];
    for (const [m, label] of modes) {
      const btn = modesGroup.createEl("button", { cls: "seraph-mode-btn", text: label });
      if (m === this.mode) btn.addClass("active");
      btn.addEventListener("click", () => void this.setMode(m));
      this.modeButtons.set(m, btn);
    }

    const controlsGroup = toolbar.createDiv({ cls: "seraph-controls" });
    const searchWrap = controlsGroup.createDiv({ cls: "seraph-search-wrap" });
    this.searchInputEl = searchWrap.createEl("input", {
      cls: "seraph-search-input",
      type: "text",
      placeholder: "Buscar conceptos, ecuaciones, hitos, notas...",
    });
    this.searchResultsEl = searchWrap.createDiv({ cls: "seraph-search-results hidden" });
    this.searchInputEl.addEventListener("input", () => void this.handleSearchInput());
    this.searchInputEl.addEventListener("keydown", (e) => {
      if (e.key === "Escape") this.searchResultsEl.addClass("hidden");
    });

    const domainSelect = controlsGroup.createEl("select", { cls: "seraph-select" });
    domainSelect.createEl("option", { value: "all", text: "Todos los dominios" });
    for (const [dom, meta] of Object.entries(DOMAIN_META)) {
      if (dom === "seraph-memory") continue;
      domainSelect.createEl("option", { value: dom, text: meta.label });
    }
    domainSelect.addEventListener("change", () => {
      this.domainFilter = domainSelect.value;
      this.canvas?.setDomainFilter(this.domainFilter);
      this.updateHud();
    });

    this.projectSelectEl = controlsGroup.createEl("select", { cls: "seraph-select" });
    this.projectSelectEl.createEl("option", { value: "project-phi", text: "Proyecto: Campo Φ" });
    this.projectSelectEl.value = this.deps.getSettings().selectedProjectId || "project-phi";
    this.projectSelectEl.addEventListener("change", async () => {
      this.deps.getSettings().selectedProjectId = this.projectSelectEl.value;
      await this.deps.saveSettings();
      await this.refreshData();
    });

    const boilerBtn = controlsGroup.createEl("button", {
      cls: `seraph-btn ${this.deps.getSettings().hideBoilerplateIndexNodes ? "active" : ""}`,
      text: "Ocultar Índice/Base",
    });
    boilerBtn.addEventListener("click", async () => {
      const s = this.deps.getSettings();
      s.hideBoilerplateIndexNodes = !s.hideBoilerplateIndexNodes;
      boilerBtn.toggleClass("active", s.hideBoilerplateIndexNodes);
      await this.deps.saveSettings();
      await this.refreshData();
    });

    // 3. Cuerpo dividido: Canvas cognitivo + Panel contextual
    const workspace = root.createDiv({ cls: "seraph-workspace" });
    const stagePane = workspace.createDiv({ cls: "seraph-stage-pane" });
    const canvasHost = stagePane.createDiv({ cls: "seraph-canvas-host" });
    const hudBar = stagePane.createDiv({ cls: "seraph-hud-bar" });
    this.hudStatsEl = hudBar.createSpan({ cls: "seraph-hud-stats", text: "Cargando bóveda…" });
    const zoomGroup = hudBar.createDiv({ cls: "seraph-zoom-group" });
    const zOut = zoomGroup.createEl("button", { cls: "seraph-btn-sm", text: "−" });
    const zReset = zoomGroup.createEl("button", { cls: "seraph-btn-sm", text: "1:1" });
    const zIn = zoomGroup.createEl("button", { cls: "seraph-btn-sm", text: "+" });
    const expBtn = zoomGroup.createEl("button", { cls: "seraph-btn-sm", text: "Solo vecinos" });
    zOut.addEventListener("click", () => this.canvas?.zoomOut());
    zReset.addEventListener("click", () => this.canvas?.resetCamera());
    zIn.addEventListener("click", () => this.canvas?.zoomIn());
    expBtn.addEventListener("click", () => {
      if (!this.canvas) return;
      const focused = this.canvas.toggleNeighborsExpansion();
      expBtn.toggleClass("active", focused);
      this.updateHud();
    });

    this.canvas = new OphanimCanvas(canvasHost, {
      onSelectNode: (id) => {
        this.selectedId = id;
        if (id) {
          this.setRightTab("node");
        } else {
          this.renderRightPanel();
        }
      },
      onOpenNote: (relPath) => void this.openNoteInObsidian(relPath),
      onEyeClick: () => {
        this.selectedId = null;
        this.setRightTab("dashboard");
        new Notice("SERAPH Eye · Panel de memoria global y estado activo");
      },
    });
    this.canvas.setMaxNodes(this.deps.getSettings().maxRenderedNodes || 180);
    this.canvas.start();

    const rightPane = workspace.createDiv({ cls: "seraph-right-pane" });
    const rightTabs = rightPane.createDiv({ cls: "seraph-right-tabs" });
    const tabs: Array<[InspectorTab, string]> = [
      ["dashboard", "Dashboard"],
      ["node", "Inspector"],
      ["actions", "Acciones"],
      ["sync", "SERAPH"],
    ];
    for (const [tab, label] of tabs) {
      const btn = rightTabs.createEl("button", { cls: "seraph-tab-btn", text: label });
      if (tab === this.rightTab) btn.addClass("active");
      btn.addEventListener("click", () => this.setRightTab(tab));
      this.tabButtons.set(tab, btn);
    }
    this.rightBodyEl = rightPane.createDiv({ cls: "seraph-right-body" });

    await this.refreshData();
  }

  async onClose(): Promise<void> {
    if (this.refreshDebounce !== null) {
      window.clearTimeout(this.refreshDebounce);
      this.refreshDebounce = null;
    }
    this.canvas?.dispose();
    this.canvas = null;
  }

  async setMode(mode: ArchiveViewMode): Promise<void> {
    this.mode = mode;
    for (const [m, btn] of this.modeButtons.entries()) {
      btn.toggleClass("active", m === mode);
    }
    this.canvas?.setMode(mode);
    this.updateHud();
  }

  setRightTab(tab: InspectorTab): void {
    this.rightTab = tab;
    for (const [t, btn] of this.tabButtons.entries()) {
      btn.toggleClass("active", t === tab);
    }
    this.renderRightPanel();
  }

  onSeraphStatus(connected: boolean, info?: string): void {
    this.seraphConnected = connected;
    this.connectionText = info || (connected ? "SERAPH sincronizado" : "Modo local Obsidian");
    if (this.statusPillEl) {
      this.statusPillEl.setText(this.connectionText);
      this.statusPillEl.toggleClass("online", connected);
      this.statusPillEl.toggleClass("offline", !connected);
    }
    this.canvas?.setSeraphConnected(connected);
    if (this.rightTab === "sync") this.renderRightPanel();
  }

  onSeraphEvent(msg: SeraphEventMessage): void {
    const line = `${new Date().toLocaleTimeString()} · ${msg.type}`;
    this.eventLog = [line, ...this.eventLog].slice(0, 35);
    this.scheduleRefresh();
  }

  scheduleRefresh(): void {
    if (this.refreshDebounce !== null) {
      window.clearTimeout(this.refreshDebounce);
    }
    this.refreshDebounce = window.setTimeout(() => {
      this.refreshDebounce = null;
      void this.refreshData();
    }, 350);
  }

  async refreshData(): Promise<void> {
    const settings = this.deps.getSettings();
    const projectId = settings.selectedProjectId || "project-phi";
    const includeBoiler = !settings.hideBoilerplateIndexNodes;

    // Intenta SERAPH Engine primero; si está apagado o falla, usa lectura autónoma local de Obsidian
    const online = await this.deps.client.checkHealth();
    let dash: DashboardSummary | null = null;
    let graph: GraphSnapshot | null = null;
    let research: ResearchTreeData | null = null;
    let comp: CompetencyTreeData | null = null;
    let timeline: TimelineItem[] = [];

    if (online) {
      const [d, g, r, c, tl] = await Promise.all([
        this.deps.client.getDashboard(),
        this.deps.client.getGraph(includeBoiler),
        this.deps.client.getResearchTree(projectId),
        this.deps.client.getCompetencies(),
        this.deps.client.getTimeline(),
      ]);
      dash = d;
      graph = g;
      research = r;
      comp = c;
      timeline = tl?.items ?? [];
    }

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
    this.canvas?.setData({
      graph: this.graphData,
      research: this.researchData,
      competencies: this.competencyData,
      timeline: this.timelineData,
    });
    this.updateHud();
    this.renderRightPanel();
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
    if (!this.hudStatsEl || !this.canvas) return;
    const stats = this.canvas.getRenderStats();
    const edgesCount = this.graphData?.edge_count ?? 0;
    const projPct =
      this.researchData?.progress?.progress_pct !== null && this.researchData?.progress?.progress_pct !== undefined
        ? `${this.researchData.progress.progress_pct}% validado`
        : "Sin hitos validados";
    const capText = stats.truncated ? ` (acotado a ${stats.rendered})` : "";
    this.hudStatsEl.setText(
      `Nodos: ${stats.rendered}/${stats.total}${capText} · Relaciones: ${edgesCount} · ${this.researchData?.title || "Proyecto"}: ${projPct}`
    );
  }

  private async handleSyncClick(): Promise<void> {
    if (this.seraphConnected) {
      const res = await this.deps.client.syncVault(true);
      new Notice(res ? "SERAPH Neural Archive sincronizado." : "Reconexión local completada.");
    } else {
      new Notice("SERAPH desconectado: índice actualizado desde MetadataCache de Obsidian.");
    }
    await this.refreshData();
  }

  private async handleSearchInput(): Promise<void> {
    const q = this.searchInputEl.value.trim();
    this.searchResultsEl.empty();
    if (!q) {
      this.searchResultsEl.addClass("hidden");
      return;
    }
    this.searchResultsEl.removeClass("hidden");

    if (this.seraphConnected) {
      const filters = this.domainFilter !== "all" ? { domain: this.domainFilter } : undefined;
      const hybrid = await this.deps.client.searchHybrid(q, filters);
      if (hybrid?.results?.length) {
        for (const r of hybrid.results.slice(0, 10)) {
          const row = this.searchResultsEl.createDiv({ cls: "seraph-search-item" });
          row.createDiv({ cls: "seraph-search-item-title", text: r.title });
          row.createDiv({
            cls: "seraph-search-item-meta",
            text: `${r.domain} · ${r.entity_type} · score ${r.hybrid_score.toFixed(2)}`,
          });
          row.addEventListener("click", () => {
            this.searchResultsEl.addClass("hidden");
            this.selectAndFocusNode(r.note_id, r.rel_path);
          });
        }
        return;
      }
    }

    const local = this.deps.vaultReader.localSearch(q);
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
        this.selectAndFocusNode(nd.id, nd.rel_path);
      });
    }
  }

  private selectAndFocusNode(id: string, relPath?: string): void {
    this.selectedId = id;
    this.canvas?.setSelectedId(id, true);
    this.setRightTab("node");
    if (relPath && !this.graphData?.nodes.some((n) => n.id === id)) {
      void this.openNoteInObsidian(relPath);
    }
  }

  private async openNoteInObsidian(relPath: string): Promise<void> {
    const file = this.app.vault.getAbstractFileByPath(relPath);
    if (file instanceof TFile) {
      const leaf = this.app.workspace.getLeaf(false);
      await leaf.openFile(file);
    } else {
      new Notice(`No se encontró la nota en bóveda: ${relPath}`);
    }
  }

  private renderRightPanel(): void {
    if (!this.rightBodyEl) return;
    this.rightBodyEl.empty();

    if (this.rightTab === "dashboard") {
      this.renderDashboardTab();
    } else if (this.rightTab === "node") {
      this.renderInspectorTab();
    } else if (this.rightTab === "actions") {
      this.renderActionsTab();
    } else {
      this.renderSyncTab();
    }
  }

  private renderDashboardTab(): void {
    const dash = this.dashboardData;
    if (!dash) {
      this.rightBodyEl.createDiv({ cls: "seraph-muted", text: "Sin datos disponibles todavía." });
      return;
    }

    // Acciones rápidas reales
    const quick = this.rightBodyEl.createDiv({ cls: "seraph-card" });
    quick.createDiv({ cls: "seraph-card-h", text: "Acciones rápidas" });
    const qRow = quick.createDiv({ cls: "seraph-btn-row" });
    const bNote = qRow.createEl("button", { cls: "seraph-btn", text: "+ Nota semántica" });
    const bMile = qRow.createEl("button", { cls: "seraph-btn", text: "+ Hito" });
    const bTree = qRow.createEl("button", { cls: "seraph-btn", text: "Ver Árbol Φ" });
    bNote.addEventListener("click", () => this.setRightTab("actions"));
    bMile.addEventListener("click", () => this.setRightTab("actions"));
    bTree.addEventListener("click", () => void this.setMode("research-tree"));

    // Investigaciones activas
    this.renderProjectSection("Investigaciones activas", dash.active_research);
    this.renderProjectSection("Proyectos activos", dash.active_projects);

    // Hitos pendientes
    const msCard = this.rightBodyEl.createDiv({ cls: "seraph-card" });
    msCard.createDiv({ cls: "seraph-card-h", text: `Hitos pendientes (${dash.pending_milestones.length})` });
    if (!dash.pending_milestones.length) {
      msCard.createDiv({ cls: "seraph-muted", text: "No hay hitos pendientes sin validar." });
    } else {
      for (const m of dash.pending_milestones.slice(0, 8)) {
        const vis = STATUS_VISUALS[m.status] ?? STATUS_VISUALS.pending;
        const item = msCard.createDiv({ cls: "seraph-list-item" });
        item.createSpan({ cls: "seraph-glyph", text: vis.symbol }).style.color = vis.color;
        item.createSpan({ cls: "seraph-item-title", text: `${m.title}` });
        item.createSpan({ cls: "seraph-badge", text: `${m.weight ?? 0}%` });
        item.addEventListener("click", () => void this.openNoteInObsidian(m.rel_path));
      }
    }

    // Tareas prioritarias
    const taskCard = this.rightBodyEl.createDiv({ cls: "seraph-card" });
    taskCard.createDiv({ cls: "seraph-card-h", text: `Tareas activas (${dash.priority_tasks.length})` });
    if (!dash.priority_tasks.length) {
      taskCard.createDiv({ cls: "seraph-muted", text: "Sin tareas pendientes [ ] detectadas en notas." });
    } else {
      for (const t of dash.priority_tasks.slice(0, 8)) {
        const item = taskCard.createDiv({ cls: "seraph-list-item" });
        item.createSpan({ cls: "seraph-item-title", text: t.text });
        if (t.priority === "high") item.createSpan({ cls: "seraph-badge warn", text: "Prioritaria" });
        item.addEventListener("click", () => void this.openNoteInObsidian(t.rel_path));
      }
    }

    // Contradicciones y preguntas abiertas
    const ctrCard = this.rightBodyEl.createDiv({ cls: "seraph-card" });
    ctrCard.createDiv({
      cls: "seraph-card-h",
      text: `Contradicciones y preguntas (${dash.contradictions.length})`,
    });
    if (!dash.contradictions.length) {
      ctrCard.createDiv({ cls: "seraph-muted", text: "Sin contradicciones registradas." });
    } else {
      for (const c of dash.contradictions.slice(0, 6)) {
        const item = ctrCard.createDiv({ cls: "seraph-list-item" });
        item.createSpan({
          cls: "seraph-glyph",
          text: c.entity_type === "contradiction" ? "⚡" : "?",
        }).style.color = c.entity_type === "contradiction" ? "#EF4444" : "#F59E0B";
        item.createSpan({ cls: "seraph-item-title", text: c.title });
        item.addEventListener("click", () => void this.openNoteInObsidian(c.rel_path));
      }
    }

    // Competencias en desarrollo
    const compCard = this.rightBodyEl.createDiv({ cls: "seraph-card" });
    compCard.createDiv({
      cls: "seraph-card-h",
      text: `Competencias en desarrollo (${dash.developing_competencies.length})`,
    });
    for (const c of dash.developing_competencies.slice(0, 6)) {
      const item = compCard.createDiv({ cls: "seraph-list-item" });
      item.createSpan({
        cls: "seraph-glyph",
        text: c.ready_to_study ? "◐" : "○",
      }).style.color = c.ready_to_study ? "#38BDF8" : "#94A3B8";
      item.createSpan({ cls: "seraph-item-title", text: c.title });
      item.createSpan({
        cls: "seraph-badge",
        text: c.ready_to_study ? "Lista" : `${c.unmet_prerequisites.length} prerreq.`,
      });
      item.addEventListener("click", () => void this.openNoteInObsidian(c.rel_path));
    }

    // Sesiones recientes y documentos incorporados
    const recCard = this.rightBodyEl.createDiv({ cls: "seraph-card" });
    recCard.createDiv({ cls: "seraph-card-h", text: "Sesiones y documentos recientes" });
    const combined = [...dash.recent_sessions.slice(0, 3), ...dash.recent_documents.slice(0, 5)];
    for (const d of combined) {
      const item = recCard.createDiv({ cls: "seraph-list-item" });
      item.createSpan({ cls: "seraph-item-title", text: d.title });
      item.createSpan({ cls: "seraph-badge", text: d.updated || "reciente" });
      item.addEventListener("click", () => void this.openNoteInObsidian(d.rel_path));
    }
  }

  private renderProjectSection(title: string, items: DashboardSummary["active_research"]): void {
    const card = this.rightBodyEl.createDiv({ cls: "seraph-card" });
    card.createDiv({ cls: "seraph-card-h", text: `${title} (${items.length})` });
    if (!items.length) {
      card.createDiv({ cls: "seraph-muted", text: "Ninguno activo actualmente." });
      return;
    }
    for (const p of items) {
      const wrap = card.createDiv({ cls: "seraph-proj-item" });
      const top = wrap.createDiv({ cls: "seraph-proj-top" });
      top.createSpan({ cls: "seraph-item-title", text: p.title });
      const pctText =
        p.progress.progress_pct !== null ? `${p.progress.progress_pct}%` : "Sin avance validado";
      top.createSpan({ cls: "seraph-badge", text: pctText });

      const bar = wrap.createDiv({ cls: "seraph-progress-track" });
      const fill = bar.createDiv({ cls: "seraph-progress-fill" });
      fill.style.width = `${p.progress.progress_pct ?? 0}%`;

      wrap.createDiv({
        cls: "seraph-muted-xs",
        text: `${p.progress.validated_milestones}/${p.progress.total_milestones} hitos validados · ${p.contradictions_count} contradicciones`,
      });
      wrap.addEventListener("click", () => void this.openNoteInObsidian(p.rel_path));
    }
  }

  private renderInspectorTab(): void {
    const nd = this.findSelectedArchiveNode();
    if (!nd) {
      const card = this.rightBodyEl.createDiv({ cls: "seraph-card" });
      card.createDiv({ cls: "seraph-card-h", text: "SERAPH Eye · Inspección cognitiva" });
      card.createDiv({
        cls: "seraph-muted",
        text: "Selecciona un nodo en el lienzo Ophanim o un hito para inspeccionar su semántica, evidencias y relaciones verificadas.",
      });
      if (this.researchData) {
        card.createDiv({
          cls: "seraph-meta-line",
          text: `${this.researchData.title}: ${this.researchData.progress.validated_milestones}/${this.researchData.progress.total_milestones} hitos validados (${this.researchData.progress.progress_pct ?? 0}%). ${this.researchData.progress.disclaimer}`,
        });
      }
      return;
    }

    const card = this.rightBodyEl.createDiv({ cls: "seraph-card" });
    const meta = DOMAIN_META[nd.domain] ?? DOMAIN_META.system;
    const vis = STATUS_VISUALS[(nd.status || "").toLowerCase()] ?? STATUS_VISUALS.pending;

    card.createDiv({ cls: "seraph-card-h", text: nd.title });
    const badges = card.createDiv({ cls: "seraph-badge-row" });
    const domB = badges.createSpan({ cls: "seraph-badge", text: meta.label });
    domB.style.borderColor = meta.color;
    domB.style.color = meta.color;
    badges.createSpan({ cls: "seraph-badge", text: nd.entity_type });
    const stB = badges.createSpan({ cls: "seraph-badge", text: `${vis.symbol} ${vis.label}` });
    stB.style.color = vis.color;

    card.createDiv({ cls: "seraph-meta-line", text: `ID: ${nd.id}` });
    card.createDiv({ cls: "seraph-meta-line", text: `Ruta: ${nd.rel_path}` });
    card.createDiv({ cls: "seraph-meta-line", text: `Estado epistémico: ${nd.epistemic_status}` });
    card.createDiv({
      cls: "seraph-meta-line",
      text: `Validado con evidencia: ${nd.validated ? "Sí" : "No"} · Origen: ${nd.provenance || "no declarado"}`,
    });
    if (nd.excerpt) {
      card.createDiv({ cls: "seraph-excerpt", text: nd.excerpt });
    }

    const actRow = card.createDiv({ cls: "seraph-btn-row" });
    const openBtn = actRow.createEl("button", { cls: "seraph-btn primary", text: "Abrir nota" });
    openBtn.addEventListener("click", () => void this.openNoteInObsidian(nd.rel_path));
    const focusBtn = actRow.createEl("button", { cls: "seraph-btn", text: "Centrar cámara" });
    focusBtn.addEventListener("click", () => this.canvas?.setSelectedId(nd.id, true));

    // Relaciones verificadas vs IA propuestas
    const edges = (this.graphData?.edges ?? []).filter((e) => e.source === nd.id || e.target === nd.id);
    const relCard = this.rightBodyEl.createDiv({ cls: "seraph-card" });
    relCard.createDiv({ cls: "seraph-card-h", text: `Conexiones semánticas (${edges.length})` });
    if (!edges.length) {
      relCard.createDiv({ cls: "seraph-muted", text: "Sin relaciones semánticas explícitas aún." });
    } else {
      for (const e of edges.slice(0, 20)) {
        const row = relCard.createDiv({ cls: "seraph-list-item" });
        const other = e.source === nd.id ? e.target : e.source;
        const dir = e.source === nd.id ? "→" : "←";
        row.createSpan({ cls: "seraph-item-title", text: `${e.relation} ${dir} ${other}` });
        row.createSpan({
          cls: `seraph-badge ${e.ai_proposed ? "warn" : ""}`,
          text: e.ai_proposed ? "Propuesta IA" : "Verificada",
        });
        row.addEventListener("click", () => this.selectAndFocusNode(other));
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

  private renderActionsTab(): void {
    // 1. Crear nota semántica
    const noteCard = this.rightBodyEl.createDiv({ cls: "seraph-card" });
    noteCard.createDiv({ cls: "seraph-card-h", text: "Crear entidad en el archivo" });
    const nTitle = noteCard.createEl("input", { cls: "seraph-input", placeholder: "Título (ej. Curvatura escalar de Ricci)" });
    const nType = noteCard.createEl("select", { cls: "seraph-select full" });
    for (const t of ["concept", "equation", "theorem", "hypothesis", "experiment", "document", "study-session", "decision"]) {
      nType.createEl("option", { value: t, text: t });
    }
    const nDom = noteCard.createEl("select", { cls: "seraph-select full" });
    for (const [dom, meta] of Object.entries(DOMAIN_META)) {
      if (dom === "seraph-memory") continue;
      nDom.createEl("option", { value: dom, text: meta.label });
    }
    const nBody = noteCard.createEl("textarea", { cls: "seraph-textarea", placeholder: "Contenido o formulación inicial…" });
    const nSubmit = noteCard.createEl("button", { cls: "seraph-btn primary full", text: "Crear nota semántica" });
    nSubmit.addEventListener("click", async () => {
      const title = nTitle.value.trim();
      if (!title) {
        new Notice("Ingresa un título.");
        return;
      }
      if (this.seraphConnected) {
        const res = await this.deps.client.createNote({
          title,
          entity_type: nType.value,
          domain: nDom.value,
          body: nBody.value.trim() || `# ${title}\n\n`,
          provenance: "user_stated",
        });
        if (res?.ok) {
          new Notice(`Nota creada vía SERAPH: ${String(res.rel_path || title)}`);
          nTitle.value = "";
          nBody.value = "";
          await this.refreshData();
          return;
        }
      }
      // Autonomía offline directa vía Obsidian API pública
      const folderMap: Record<string, string> = {
        physics: "02_Physics",
        mathematics: "03_Mathematics",
        engineering: "04_Engineering",
        research: "05_Research",
        projects: "06_Projects",
        academic: "07_Academic",
        library: "08_Library",
        "cognitive-memory": "09_Cognitive Memory",
        system: "01_Inbox",
      };
      const folder = folderMap[nDom.value] || "01_Inbox";
      const safeName = title.replace(/[\\/:*?"<>|]/g, "-");
      const relPath = `${folder}/${safeName}.md`;
      const today = new Date().toISOString().slice(0, 10);
      const id = `note-${safeName.toLowerCase().replace(/[^a-z0-9]+/g, "-")}-${Date.now().toString(36)}`;
      const content = `---\nid: ${id}\ntitle: ${title}\ntype: ${nType.value}\ndomain: ${nDom.value}\nstatus: pending\nepistemic_status: exploratory\nvalidated: false\nprovenance: user_stated\ncreated: ${today}\nupdated: ${today}\n---\n\n# ${title}\n\n${nBody.value.trim()}\n`;
      await this.app.vault.create(relPath, content);
      new Notice(`Nota creada localmente: ${relPath}`);
      nTitle.value = "";
      nBody.value = "";
      await this.refreshData();
    });

    // 2. Añadir relación semántica explícita
    const relCard = this.rightBodyEl.createDiv({ cls: "seraph-card" });
    relCard.createDiv({ cls: "seraph-card-h", text: "Enlazar entidades semánticamente" });
    const rSrc = relCard.createEl("input", {
      cls: "seraph-input",
      placeholder: "ID o ruta origen",
      value: this.selectedId || "",
    });
    const rType = relCard.createEl("select", { cls: "seraph-select full" });
    for (const r of RELATION_OPTIONS) {
      rType.createEl("option", { value: r, text: r });
    }
    const rDst = relCard.createEl("input", { cls: "seraph-input", placeholder: "ID o ruta destino" });
    const rJust = relCard.createEl("input", { cls: "seraph-input", placeholder: "Justificación científica o conceptual" });
    const rBtn = relCard.createEl("button", { cls: "seraph-btn full", text: "Registrar relación" });
    rBtn.addEventListener("click", async () => {
      if (!rSrc.value.trim() || !rDst.value.trim()) {
        new Notice("Especifica origen y destino.");
        return;
      }
      if (!this.seraphConnected) {
        new Notice("Conecta SERAPH para enlazar con validación anticolisión de ciclos y grafo.");
        return;
      }
      const res = await this.deps.client.linkEntities({
        source: rSrc.value.trim(),
        target: rDst.value.trim(),
        relation: rType.value,
        justification: rJust.value.trim(),
        provenance: "user_stated",
        ai_proposed: false,
        verified: true,
      });
      if (res?.ok) {
        new Notice("Relación semántica registrada.");
        rDst.value = "";
        rJust.value = "";
        await this.refreshData();
      } else {
        new Notice("No se pudo registrar la relación.");
      }
    });

    // 3. Añadir hito de investigación
    const mCard = this.rightBodyEl.createDiv({ cls: "seraph-card" });
    mCard.createDiv({ cls: "seraph-card-h", text: "Añadir hito al proyecto activo" });
    const mTitle = mCard.createEl("input", { cls: "seraph-input", placeholder: "Título del hito" });
    const mWeight = mCard.createEl("input", { cls: "seraph-input", type: "number", value: "5", placeholder: "Peso numérico" });
    const mBtn = mCard.createEl("button", { cls: "seraph-btn full", text: "Añadir hito" });
    mBtn.addEventListener("click", async () => {
      const pid = this.deps.getSettings().selectedProjectId || "project-phi";
      if (!mTitle.value.trim()) return;
      if (!this.seraphConnected) {
        new Notice("Conecta SERAPH para registrar hitos y recalcular el árbol DAG automáticamente.");
        return;
      }
      const res = await this.deps.client.createMilestone(pid, {
        title: mTitle.value.trim(),
        weight: Number(mWeight.value) || 5,
      });
      if (res?.ok) {
        new Notice("Hito añadido al árbol de investigación.");
        mTitle.value = "";
        await this.refreshData();
      }
    });
  }

  private renderSyncTab(): void {
    const card = this.rightBodyEl.createDiv({ cls: "seraph-card" });
    card.createDiv({ cls: "seraph-card-h", text: "Coordinación SERAPH Engine" });
    card.createDiv({
      cls: "seraph-meta-line",
      text: `Estado: ${this.seraphConnected ? "Conectado (bidireccional en vivo)" : "Desconectado (autonomía local de Obsidian)"}`,
    });
    card.createDiv({ cls: "seraph-meta-line", text: `Endpoint HTTP: ${this.deps.getSettings().seraphHttpUrl}` });
    card.createDiv({
      cls: "seraph-meta-line",
      text: `Embeddings activos: ${this.dashboardData?.embeddings?.active_model || "índice local"}`,
    });
    if (this.dashboardData?.graph_stats) {
      const gs = this.dashboardData.graph_stats;
      card.createDiv({
        cls: "seraph-meta-line",
        text: `Estadísticas reales: ${gs.substantive_nodes} entidades · ${gs.relations} relaciones · ${gs.broken_links} enlaces rotos`,
      });
    }

    const row = card.createDiv({ cls: "seraph-btn-row" });
    const reconBtn = row.createEl("button", { cls: "seraph-btn primary", text: "Reconectar" });
    reconBtn.addEventListener("click", async () => {
      this.deps.client.connectWebSocket();
      await this.refreshData();
    });
    const fullSyncBtn = row.createEl("button", { cls: "seraph-btn", text: "Reindexar todo" });
    fullSyncBtn.addEventListener("click", () => void this.handleSyncClick());

    const logCard = this.rightBodyEl.createDiv({ cls: "seraph-card" });
    logCard.createDiv({ cls: "seraph-card-h", text: "Registro de eventos en tiempo real" });
    if (!this.eventLog.length) {
      logCard.createDiv({ cls: "seraph-muted", text: "Sin eventos recibidos aún en esta sesión." });
    } else {
      for (const l of this.eventLog) {
        logCard.createDiv({ cls: "seraph-log-line", text: l });
      }
    }
  }
}
