export type ArchiveViewMode =
  | "ophanim"
  | "graph"
  | "research-tree"
  | "competency-tree"
  | "timeline";

export type InspectorTab = "dashboard" | "node" | "actions" | "sync";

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
  color: string;
  status: string;
  epistemic_status: string;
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

export interface DashboardSummary {
  ok: boolean;
  vault_name: string;
  seraph_connected: boolean;
  obsidian_connected: boolean;
  active_research: ProjectListItem[];
  active_projects: ProjectListItem[];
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

export interface OphanimPluginSettings {
  seraphHttpUrl: string;
  seraphWsUrl: string;
  authToken: string;
  openDashboardOnStartup: boolean;
  hideBoilerplateIndexNodes: boolean;
  maxRenderedNodes: number;
  selectedProjectId: string;
}

export const DEFAULT_SETTINGS: OphanimPluginSettings = {
  seraphHttpUrl: "http://127.0.0.1:8765",
  seraphWsUrl: "ws://127.0.0.1:8765/ws/archive",
  authToken: "",
  openDashboardOnStartup: true,
  hideBoilerplateIndexNodes: true,
  maxRenderedNodes: 180,
  selectedProjectId: "project-phi",
};

export const DOMAIN_META: Record<
  string,
  { label: string; color: string; angleDeg: number }
> = {
  physics: { label: "Física", color: "#60A5FA", angleDeg: -90 },
  mathematics: { label: "Matemáticas", color: "#A78BFA", angleDeg: -45 },
  engineering: { label: "Ingeniería", color: "#2DD4BF", angleDeg: 0 },
  research: { label: "Investigación", color: "#FBBF24", angleDeg: 45 },
  projects: { label: "Proyectos", color: "#818CF8", angleDeg: 90 },
  academic: { label: "Formación", color: "#F472B6", angleDeg: 135 },
  library: { label: "Biblioteca", color: "#94A3B8", angleDeg: 180 },
  "cognitive-memory": { label: "Memoria Cognitiva", color: "#E9D5FF", angleDeg: -135 },
  "seraph-memory": { label: "Memoria SERAPH", color: "#E9D5FF", angleDeg: -135 },
  system: { label: "Núcleo SERAPH", color: "#8B5CF6", angleDeg: -158 },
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
};

export const RELATION_OPTIONS = [
  "requires",
  "depends_on",
  "derives_from",
  "supports",
  "contradicts",
  "applies_to",
  "belongs_to",
  "references",
  "extends",
  "supersedes",
  "related_to",
] as const;
