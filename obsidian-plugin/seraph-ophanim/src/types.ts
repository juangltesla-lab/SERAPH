export type ArchiveViewMode =
  | "ophanim"
  | "neural-brain"
  | "knowledge-universe"
  | "research-tree"
  | "competency-tree"
  | "timeline";

export type GraphicsQuality = "eco" | "balanced" | "cinematic";

export type InspectorMode = "eye" | "node" | "actions" | "diagnostics";

export interface SemanticRelation {
  source?: string;
  target: string;
  relation: string;
  justification?: string;
  provenance?: string;
  ai_proposed: boolean;
  verified: boolean;
  origin?: string;
}

export interface ArchiveNode {
  id: string;
  rel_path: string;
  title: string;
  entity_type: string;
  domain: string;
  macro_domain?: string;
  secondary_domains?: string[];
  secondary_macro_domains?: string[];
  subregion?: string;
  color: string;
  status: string;
  learning_state?: string;
  project_state?: string;
  hypothesis_state?: string;
  epistemic_status: string;
  epistemic_outcome?: string;
  archived?: boolean;
  project?: string;
  weight?: number | null;
  validated: boolean;
  ai_generated?: boolean;
  provenance?: string;
  created?: string;
  updated?: string;
  revision?: string;
  degree: number;
  evidence?: string[];
  dependencies?: string[];
  prerequisites?: string[];
  references?: string[];
  relations?: SemanticRelation[];
  excerpt?: string;
}

export interface ArchiveEdge {
  source: string;
  target: string;
  relation: string;
  justification?: string;
  provenance?: string;
  ai_proposed?: boolean;
  verified?: boolean;
  origin?: string;
}

export interface GraphSnapshot {
  nodes: ArchiveNode[];
  edges: ArchiveEdge[];
  node_count: number;
  edge_count: number;
  domain_colors: Record<string, string>;
}

export interface ProgressSummary {
  progress_pct: number | null;
  validated_weight: number;
  total_weight: number;
  validated_milestones: number;
  total_milestones: number;
  by_status: Record<string, number>;
  disclaimer: string;
}

export interface ResearchTreeNode {
  id: string;
  title: string;
  rel_path: string;
  entity_type: string;
  stage_order?: number;
  stage?: string;
  status: string;
  status_label: string;
  status_color: string;
  status_symbol: string;
  weight: number;
  validated: boolean;
  evidence: string[];
  dependencies: string[];
  criteria?: string;
  updated?: string;
  level: number;
}

export interface ResearchTreeData {
  ok: boolean;
  project_id: string;
  title: string;
  rel_path: string;
  progress: ProgressSummary;
  nodes: ResearchTreeNode[];
  annotations: Array<{
    id: string;
    title: string;
    rel_path: string;
    entity_type: string;
    status: string;
    status_color: string;
    updated?: string;
  }>;
  edges: Array<{ source: string; target: string; relation: string }>;
  has_cycles: boolean;
}

export interface CompetencyTreeNode {
  id: string;
  title: string;
  rel_path: string;
  domain: string;
  track: string;
  status: string;
  acquired: boolean;
  ready_to_study: boolean;
  prerequisites: string[];
  unmet_prerequisites: string[];
  learning_objectives: string[];
  evidence: string[];
  review_date?: string;
  level: number;
}

export interface CompetencyTreeData {
  ok: boolean;
  domain: string;
  total_competencies: number;
  acquired_competencies: number;
  nodes: CompetencyTreeNode[];
  edges: Array<{ source: string; target: string; relation: string }>;
  recommended_next: Array<{ id: string; title: string; track: string; rel_path: string }>;
  evidence_policy: string;
}

export interface ProjectListItem {
  project_id: string;
  title: string;
  rel_path: string;
  entity_type: string;
  domain: string;
  status: string;
  updated?: string;
  progress: ProgressSummary;
  contradictions_count: number;
  open_questions_count: number;
}

export interface MacroDomainOverviewItem {
  id: string;
  label: string;
  color: string;
  ring_index: number;
  primary_documents: number;
  interdisciplinary_links: number;
  active_research: number;
  tech_projects: number;
  experiments_recorded: number;
  open_problems: number;
  demonstrated_competencies: number;
  total_competencies: number;
  pending_development: boolean;
}

export interface FocusGuidanceSummary {
  ok: boolean;
  active_research: Array<{ project_id: string; title: string; status: string }>;
  active_projects: Array<{ project_id: string; title: string; status: string }>;
  suspended_items: Array<{ note_id: string; title: string; rel_path: string; domain: string; status: string }>;
  exploratory_count: number;
  high_leverage_prerequisites: Array<{ id: string; title: string; domain: string; unlocks_count: number; ready_to_study: boolean }>;
  dispersion_risk: boolean;
  recommendation: string;
}

export interface DashboardSummary {
  ok: boolean;
  vault_name: string;
  seraph_connected: boolean;
  obsidian_connected: boolean;
  last_sync_utc?: string;
  event_seq?: number;
  active_research: ProjectListItem[];
  active_projects: ProjectListItem[];
  macro_domains?: MacroDomainOverviewItem[];
  focus_guidance?: FocusGuidanceSummary;
  priority_tasks: Array<{
    task_key: string;
    note_id: string;
    rel_path: string;
    project: string;
    domain: string;
    text: string;
    completed: boolean;
    priority: string;
  }>;
  pending_milestones: Array<{
    note_id: string;
    title: string;
    rel_path: string;
    project: string;
    status: string;
    weight?: number;
    updated?: string;
  }>;
  contradictions: Array<{
    note_id: string;
    title: string;
    rel_path: string;
    project: string;
    status: string;
    entity_type: string;
    updated?: string;
  }>;
  recent_sessions: Array<{
    note_id: string;
    title: string;
    rel_path: string;
    project: string;
    updated?: string;
  }>;
  developing_competencies: CompetencyTreeNode[];
  recent_documents: Array<{
    note_id: string;
    title: string;
    rel_path: string;
    domain: string;
    entity_type: string;
    updated?: string;
  }>;
  graph_stats: {
    substantive_nodes: number;
    relations: number;
    broken_links: number;
  };
  embeddings?: {
    active_model: string;
    onnx_neural?: { files_present: boolean; loaded: boolean };
  };
}

export interface TimelineItem {
  id: string;
  title: string;
  rel_path: string;
  domain: string;
  color: string;
  entity_type: string;
  status: string;
  project?: string;
  date: string;
}

export interface ArchiveEventEnvelope {
  event_id?: string;
  seq?: number;
  type: string;
  entity_id?: string;
  source?: string;
  ts?: number;
  ts_utc?: string;
  revision?: string;
  correlation_id?: string;
  payload?: Record<string, unknown>;
  vault_name?: string;
  obsidian_connected?: boolean;
  current_seq?: number;
  last_sync_utc?: string;
}

export interface OphanimGestureBridge {
  applyOrbitDelta: (dx: number, dy: number) => void;
  applyZoomDelta: (dz: number) => void;
  applyPanDelta: (dx: number, dy: number) => void;
  selectAtNdc: (ndcX: number, ndcY: number) => string | null;
}

export interface OphanimPluginSettings {
  seraphHttpUrl: string;
  seraphWsUrl: string;
  authToken: string;
  openDashboardOnStartup: boolean;
  hideBoilerplateIndexNodes: boolean;
  maxRenderedNodes: number;
  selectedProjectId: string;
  graphicsQuality: GraphicsQuality;
  reducedMotion: boolean;
  showLabels: boolean;
}

export const DEFAULT_SETTINGS: OphanimPluginSettings = {
  seraphHttpUrl: "http://127.0.0.1:8765",
  seraphWsUrl: "ws://127.0.0.1:8765/ws/archive",
  authToken: "",
  openDashboardOnStartup: true,
  hideBoilerplateIndexNodes: true,
  maxRenderedNodes: 1500,
  selectedProjectId: "project-phi",
  graphicsQuality: "balanced",
  reducedMotion: false,
  showLabels: true,
};

/** Paleta cromática oficial Sección 8 + 12 Macro-Dominios Sección 24 */
export const NEXUS_PALETTE = {
  deepBackground: "#05060D",
  surface: "#0C1020",
  seraphCore: "#E9D5FF",
  primaryEnergy: "#A855F7",
  secondaryFilaments: "#6366F1",
  interdisciplinaryFilament: "#22D3EE",
  physics: "#38BDF8",
  mathematics: "#A78BFA",
  astronomy: "#60A5FA",
  engineering: "#2DD4BF",
  electronics: "#34D399",
  computing: "#22D3EE",
  ai: "#C084FC",
  photonics: "#F59E0B",
  emergingTech: "#FB7185",
  research: "#FBBF24",
  projects: "#818CF8",
  academic: "#F472B6",
  library: "#94A3B8",
  validation: "#22C55E",
  contradiction: "#EF4444",
} as const;

export interface DomainVisualSpec {
  id: string;
  label: string;
  shortLabel: string;
  color: string;
  angleDeg: number;
  ringIndex: number;
  elevation: number;
}

/** 12 grandes dominios cognitivos interdisciplinarios (Sección 24 · 4 estaciones por anillo orbital) */
export const MACRO_DOMAIN_LIST: DomainVisualSpec[] = [
  { id: "physics", label: "Física fundamental", shortLabel: "Física", color: NEXUS_PALETTE.physics, angleDeg: -90, ringIndex: 0, elevation: 0.24 },
  { id: "mathematics", label: "Matemáticas", shortLabel: "Matemáticas", color: NEXUS_PALETTE.mathematics, angleDeg: 0, ringIndex: 0, elevation: -0.22 },
  { id: "astronomy", label: "Astronomía y ciencias espaciales", shortLabel: "Astronomía", color: NEXUS_PALETTE.astronomy, angleDeg: 90, ringIndex: 0, elevation: 0.28 },
  { id: "research-projects", label: "Investigación y proyectos", shortLabel: "Inv. y Proyectos", color: NEXUS_PALETTE.research, angleDeg: 180, ringIndex: 0, elevation: -0.20 },
  { id: "engineering", label: "Ingeniería", shortLabel: "Ingeniería", color: NEXUS_PALETTE.engineering, angleDeg: -45, ringIndex: 1, elevation: 0.34 },
  { id: "electronics", label: "Electrónica y sistemas embebidos", shortLabel: "Electrónica", color: NEXUS_PALETTE.electronics, angleDeg: 45, ringIndex: 1, elevation: -0.32 },
  { id: "computing", label: "Computación", shortLabel: "Computación", color: NEXUS_PALETTE.computing, angleDeg: 135, ringIndex: 1, elevation: 0.30 },
  { id: "ai", label: "Inteligencia artificial", shortLabel: "IA y ML", color: NEXUS_PALETTE.ai, angleDeg: -135, ringIndex: 1, elevation: -0.28 },
  { id: "photonics", label: "Fotónica y tecnologías ópticas", shortLabel: "Fotónica", color: NEXUS_PALETTE.photonics, angleDeg: -22, ringIndex: 2, elevation: 0.20 },
  { id: "emerging-tech", label: "Neurociencia y tecnologías emergentes", shortLabel: "Emergentes", color: NEXUS_PALETTE.emergingTech, angleDeg: 68, ringIndex: 2, elevation: -0.24 },
  { id: "academic", label: "Formación académica", shortLabel: "Formación", color: NEXUS_PALETTE.academic, angleDeg: 158, ringIndex: 2, elevation: 0.22 },
  { id: "library-memory", label: "Biblioteca y memoria científica", shortLabel: "Biblioteca/Mem", color: NEXUS_PALETTE.library, angleDeg: -112, ringIndex: 2, elevation: -0.18 },
];

export const MACRO_DOMAIN_META: Record<string, DomainVisualSpec> = Object.fromEntries(
  MACRO_DOMAIN_LIST.map((d) => [d.id, d])
);

const DOMAIN_TO_MACRO_MAP: Record<string, string> = {
  physics: "physics",
  mathematics: "mathematics",
  astronomy: "astronomy",
  engineering: "engineering",
  electronics: "electronics",
  computing: "computing",
  ai: "ai",
  photonics: "photonics",
  "emerging-tech": "emerging-tech",
  neuroscience: "emerging-tech",
  research: "research-projects",
  projects: "research-projects",
  "research-projects": "research-projects",
  academic: "academic",
  library: "library-memory",
  "cognitive-memory": "library-memory",
  "seraph-memory": "library-memory",
  "library-memory": "library-memory",
  system: "library-memory",
  seraph: "library-memory",
};

export function resolveMacroDomain(domain: string | undefined | null): string {
  const k = String(domain || "").trim().toLowerCase().replace(/_/g, "-").replace(/ /g, "-");
  return DOMAIN_TO_MACRO_MAP[k] ?? "library-memory";
}

export const DOMAIN_META: Record<
  string,
  { label: string; color: string; angleDeg: number; ringIndex: number; elevation: number }
> = {
  ...Object.fromEntries(MACRO_DOMAIN_LIST.map((d) => [d.id, d])),
  research: { ...MACRO_DOMAIN_META["research-projects"], label: "Investigación", color: NEXUS_PALETTE.research },
  projects: { ...MACRO_DOMAIN_META["research-projects"], label: "Proyectos", color: NEXUS_PALETTE.projects },
  library: { ...MACRO_DOMAIN_META["library-memory"], label: "Biblioteca", color: NEXUS_PALETTE.library },
  "cognitive-memory": { ...MACRO_DOMAIN_META["library-memory"], label: "Memoria Cognitiva", color: NEXUS_PALETTE.seraphCore },
  "seraph-memory": { ...MACRO_DOMAIN_META["library-memory"], label: "Memoria SERAPH", color: NEXUS_PALETTE.seraphCore },
  system: { ...MACRO_DOMAIN_META["library-memory"], label: "Núcleo SERAPH", color: NEXUS_PALETTE.primaryEnergy },
};

export const STATUS_VISUALS: Record<
  string,
  { label: string; color: string; symbol: string }
> = {
  pending: { label: "Pendiente", color: "#94A3B8", symbol: "○" },
  "in-progress": { label: "En desarrollo", color: "#38BDF8", symbol: "◐" },
  "in-review": { label: "En revisión", color: "#F59E0B", symbol: "◔" },
  validated: { label: "Validado", color: "#22C55E", symbol: "●" },
  blocked: { label: "Bloqueado", color: "#EF4444", symbol: "⊘" },
  "needs-reformulation": { label: "Reformulación requerida", color: "#FB923C", symbol: "↻" },
  discarded: { label: "Descartado", color: "#64748B", symbol: "✕" },
  // 10 estados independientes Sección 25
  "exploratory-interest": { label: "Interés exploratorio", color: "#C084FC", symbol: "◇" },
  "pending-study": { label: "Pendiente de estudio", color: "#94A3B8", symbol: "○" },
  "in-training": { label: "En formación", color: "#38BDF8", symbol: "◔" },
  "in-application": { label: "En aplicación", color: "#2DD4BF", symbol: "◑" },
  "active-research": { label: "Investigación activa", color: "#FBBF24", symbol: "◈" },
  "demonstrated-competency": { label: "Competencia demostrada", color: "#22C55E", symbol: "●" },
  suspended: { label: "Suspendido", color: "#FB923C", symbol: "⏸" },
  completed: { label: "Completado", color: "#10B981", symbol: "✓" },
  proposal: { label: "Propuesta pendiente", color: "#94A3B8", symbol: "◌" },
};

export const INDEPENDENT_STATE_FILTERS: Array<[string, string]> = [
  ["all", "Todos"],
  ["active-research", "Inv. activa"],
  ["in-training", "En formación"],
  ["in-application", "En aplicación"],
  ["exploratory-interest", "Exploratorio"],
  ["pending-study", "Pendiente estudio"],
  ["demonstrated-competency", "Demostrada"],
  ["suspended", "Suspendido"],
  ["completed", "Completado"],
  ["blocked", "Bloqueado"],
];

export const EPISTEMIC_OUTCOME_VISUALS: Record<
  string,
  { label: string; color: string; symbol: string }
> = {
  valid: { label: "Resultado válido", color: "#22C55E", symbol: "●" },
  invalidated: { label: "Resultado invalidado", color: "#EF4444", symbol: "✕" },
  "pending-review": { label: "Pendiente de revisión", color: "#F59E0B", symbol: "◔" },
  "insufficient-justification": { label: "Justificación insuficiente", color: "#FB923C", symbol: "△" },
  "preserved-independent-basis": { label: "Conservado por base independiente", color: "#10B981", symbol: "◆" },
  reformulated: { label: "Resultado reformulado", color: "#38BDF8", symbol: "↻" },
};

export const RELATION_OPTIONS = [
  "requires",
  "depends_on",
  "assumes",
  "derives_from",
  "supports",
  "independently_supported_by",
  "contradicts",
  "invalidated_by",
  "applies_to",
  "belongs_to",
  "references",
  "extends",
  "supersedes",
  "related_to",
] as const;

export function normalizeViewMode(raw: string | undefined | null): ArchiveViewMode {
  const k = String(raw || "ophanim").trim().toLowerCase();
  if (k === "graph" || k === "neural-brain" || k === "brain") return "neural-brain";
  if (k === "universe" || k === "knowledge-universe") return "knowledge-universe";
  if (k === "research" || k === "research-tree") return "research-tree";
  if (k === "competency" || k === "competencies" || k === "competency-tree") return "competency-tree";
  if (k === "timeline") return "timeline";
  return "ophanim";
}
