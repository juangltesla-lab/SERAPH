/**
 * Lector nativo y autónomo de la bóveda sobre las APIs públicas de Obsidian (`Vault`, `MetadataCache`).
 * Garantiza que el plugin Ophanim siga funcionando al 100 % incluso cuando SERAPH está apagado.
 */
import type { App, TFile } from "obsidian";
import {
  ArchiveEdge,
  ArchiveNode,
  CompetencyTreeData,
  CompetencyTreeNode,
  DashboardSummary,
  DOMAIN_META,
  GraphSnapshot,
  ProgressSummary,
  ResearchTreeData,
  ResearchTreeNode,
  resolveMacroDomain,
  STATUS_VISUALS,
  TimelineItem,
} from "./types";

const FOLDER_TO_DOMAIN: Array<[string, string]> = [
  ["02_Physics/Astronomy & Astrophysics/", "astronomy"],
  ["02_Physics/Optics & Photonics/", "photonics"],
  ["02_Physics/", "physics"],
  ["03_Mathematics/", "mathematics"],
  ["04_Engineering/Electronics & Embedded/", "electronics"],
  ["04_Engineering/Computing/", "computing"],
  ["04_Engineering/AI & ML/", "ai"],
  ["04_Engineering/", "engineering"],
  ["05_Research/Emerging & Neuroscience/", "emerging-tech"],
  ["05_Research/", "research"],
  ["06_Projects/", "projects"],
  ["07_Academic/", "academic"],
  ["08_Library/", "library"],
  ["09_Cognitive Memory/", "cognitive-memory"],
  ["10_SERAPH Memory/", "seraph-memory"],
  ["11_Daily/", "cognitive-memory"],
  ["00_Home/", "system"],
  ["01_Inbox/", "system"],
  ["13_System/", "system"],
];

function inferDomain(path: string, fmDomain?: unknown): string {
  if (typeof fmDomain === "string" && fmDomain.trim()) {
    return fmDomain.trim().toLowerCase();
  }
  for (const [pref, dom] of FOLDER_TO_DOMAIN) {
    if (path.startsWith(pref)) return dom;
  }
  return "system";
}

function inferEntityType(path: string, fmType?: unknown): string {
  if (typeof fmType === "string" && fmType.trim()) {
    return fmType.trim().toLowerCase().replace(/_/g, "-").replace(/ /g, "-");
  }
  const low = path.toLowerCase();
  if (low.endsWith("índice.md") || low.endsWith("indice.md")) return "index";
  if (path.includes("/Milestones/")) return "milestone";
  if (path.includes("/Contradictions/")) return "contradiction";
  if (path.includes("/Open Questions/")) return "open-question";
  if (path.includes("/Study Sessions/") || path.includes("/Session Summaries/")) return "study-session";
  if (path.includes("/Competency Trees/") || path.includes("/Acquired Competencies/")) return "competency";
  return "document";
}

function deriveNoteId(path: string, fmId?: unknown): string {
  if (typeof fmId === "string" && fmId.trim() && fmId.trim().toLowerCase() !== "null") {
    return fmId.trim();
  }
  const clean = path.replace(/\.md$/i, "").replace(/[^a-zA-Z0-9]+/g, "-").toLowerCase();
  return `obs-${clean}`;
}

function computeProgress(milestones: ResearchTreeNode[]): ProgressSummary {
  let totalW = 0;
  let validW = 0;
  let validCount = 0;
  let eligible = 0;
  const byStatus: Record<string, number> = {
    pending: 0,
    "in-progress": 0,
    "in-review": 0,
    validated: 0,
    blocked: 0,
    "needs-reformulation": 0,
    discarded: 0,
  };
  for (const m of milestones) {
    const st = (m.status || "pending").toLowerCase();
    if (st in byStatus) byStatus[st]++;
    if (st === "discarded" || m.weight <= 0) continue;
    eligible++;
    totalW += m.weight;
    if (m.validated && st === "validated" && m.evidence.length > 0) {
      validW += m.weight;
      validCount++;
    }
  }
  return {
    progress_pct: totalW > 0 ? Math.round((10000 * validW) / totalW) / 100 : null,
    validated_weight: validW,
    total_weight: totalW,
    validated_milestones: validCount,
    total_milestones: eligible,
    by_status: byStatus,
    disclaimer:
      "Porcentaje calculado estrictamente por peso validado con evidencias; no expresa veracidad científica de la hipótesis.",
  };
}

export class LocalVaultReader {
  constructor(private app: App) {}

  readAllNodes(options?: { hideBoilerplate?: boolean }): {
    nodes: ArchiveNode[];
    edges: ArchiveEdge[];
    byId: Map<string, ArchiveNode>;
    byPath: Map<string, ArchiveNode>;
  } {
    const hideBoiler = options?.hideBoilerplate ?? true;
    const files: TFile[] = this.app.vault.getMarkdownFiles();
    const nodes: ArchiveNode[] = [];
    const byId = new Map<string, ArchiveNode>();
    const byPath = new Map<string, ArchiveNode>();

    for (const f of files) {
      if (f.path.startsWith("12_Templates/")) continue;
      const lowerName = f.name.toLowerCase();
      if (hideBoiler && (lowerName === "índice.md" || lowerName === "indice.md")) continue;

      const cache = this.app.metadataCache.getFileCache(f);
      const fm = (cache?.frontmatter ?? {}) as Record<string, unknown>;
      const nid = deriveNoteId(f.path, fm.id);
      const domain = inferDomain(f.path, fm.domain);
      const entityType = inferEntityType(f.path, fm.type);
      const evRaw = fm.evidence;
      const evidence: string[] = Array.isArray(evRaw)
        ? evRaw.map((x) => String(x)).filter(Boolean)
        : typeof evRaw === "string" && evRaw.trim()
        ? [evRaw.trim()]
        : [];
      const deps: string[] = Array.isArray(fm.dependencies)
        ? fm.dependencies.map((x) => String(x)).filter(Boolean)
        : [];
      const prereqs: string[] = Array.isArray(fm.prerequisites)
        ? fm.prerequisites.map((x) => String(x)).filter(Boolean)
        : [];

      const rawRels = Array.isArray(fm.relations) ? fm.relations : [];
      const relations = rawRels
        .filter((r): r is Record<string, unknown> => Boolean(r && typeof r === "object"))
        .map((r) => ({
          target: String(r.target ?? r.to ?? ""),
          relation: String(r.relation ?? r.type ?? "related_to"),
          justification: String(r.justification ?? ""),
          provenance: String(r.provenance ?? "yaml"),
          ai_proposed: Boolean(r.ai_proposed ?? r.ai_generated ?? false),
          verified: Boolean(r.verified ?? !(r.ai_proposed ?? false)),
          origin: "explicit_yaml",
        }))
        .filter((r) => Boolean(r.target));

      const macroDomain = resolveMacroDomain(domain);
      const secDomainsRaw = Array.isArray(fm.secondary_domains)
        ? fm.secondary_domains.map((x) => String(x).trim().toLowerCase()).filter((x) => Boolean(x) && x !== domain)
        : [];
      const secMacroDomains = Array.from(
        new Set(secDomainsRaw.map((d) => resolveMacroDomain(d)).filter((m) => m !== macroDomain))
      );

      const node: ArchiveNode = {
        id: nid,
        rel_path: f.path,
        title: typeof fm.title === "string" && fm.title.trim() ? fm.title.trim() : f.basename,
        entity_type: entityType,
        domain,
        macro_domain: macroDomain,
        secondary_domains: secDomainsRaw,
        secondary_macro_domains: secMacroDomains,
        subregion: typeof fm.subregion === "string" ? fm.subregion : "",
        color: DOMAIN_META[domain]?.color ?? DOMAIN_META[macroDomain]?.color ?? "#8B5CF6",
        status: typeof fm.status === "string" ? fm.status.trim().toLowerCase() : "",
        learning_state: typeof fm.learning_state === "string" ? fm.learning_state.trim().toLowerCase() : "",
        project_state: typeof fm.project_state === "string" ? fm.project_state.trim().toLowerCase() : "",
        hypothesis_state: typeof fm.hypothesis_state === "string" ? fm.hypothesis_state.trim().toLowerCase() : "",
        epistemic_status: typeof fm.epistemic_status === "string" ? fm.epistemic_status.trim().toLowerCase() : "unclassified",
        epistemic_outcome: typeof fm.epistemic_outcome === "string" ? fm.epistemic_outcome.trim().toLowerCase() : "",
        archived: Boolean(fm.archived ?? false) || f.path.startsWith("13_System/Archived Branches/"),
        project: typeof fm.project === "string" ? fm.project : undefined,
        weight: typeof fm.weight === "number" ? fm.weight : null,
        validated: Boolean(fm.validated ?? false),
        ai_generated: Boolean(fm.ai_generated ?? false),
        provenance: typeof fm.provenance === "string" ? fm.provenance : "",
        created: typeof fm.created === "string" ? fm.created : "",
        updated:
          typeof fm.updated === "string" && fm.updated
            ? fm.updated
            : new Date(f.stat.mtime).toISOString().slice(0, 10),
        degree: 0,
        evidence,
        dependencies: deps,
        prerequisites: prereqs,
        relations,
      };
      nodes.push(node);
      byId.set(nid.toLowerCase(), node);
      byPath.set(f.path.toLowerCase(), node);
    }

    const edges: ArchiveEdge[] = [];
    const seen = new Set<string>();
    const addEdge = (
      src: string,
      dst: string,
      relation: string,
      extra?: Partial<ArchiveEdge>
    ) => {
      if (!src || !dst || src === dst) return;
      const key = `${src}|${dst}|${relation}`;
      if (seen.has(key)) return;
      seen.add(key);
      edges.push({
        source: src,
        target: dst,
        relation,
        ai_proposed: extra?.ai_proposed ?? false,
        verified: extra?.verified ?? true,
        justification: extra?.justification ?? "",
        provenance: extra?.provenance ?? "obsidian-cache",
        origin: extra?.origin ?? "wikilink",
      });
    };

    const resolvedLinks = this.app.metadataCache.resolvedLinks || {};
    for (const nd of nodes) {
      for (const r of nd.relations ?? []) {
        const target = byId.get(r.target.toLowerCase()) ?? byPath.get(r.target.toLowerCase());
        if (target) {
          addEdge(nd.id, target.id, r.relation, {
            ai_proposed: r.ai_proposed,
            verified: r.verified,
            justification: r.justification,
            provenance: r.provenance,
            origin: "explicit_yaml",
          });
        }
      }
      for (const d of nd.dependencies ?? []) {
        const target = byId.get(d.toLowerCase());
        if (target) addEdge(nd.id, target.id, "depends_on", { origin: "dependency" });
      }
      for (const p of nd.prerequisites ?? []) {
        const target = byId.get(p.toLowerCase());
        if (target) addEdge(nd.id, target.id, "requires", { origin: "dependency" });
      }
      if (nd.project) {
        const prj = byId.get(nd.project.toLowerCase());
        if (prj) addEdge(nd.id, prj.id, "belongs_to", { origin: "dependency" });
      }
      const linksObj = resolvedLinks[nd.rel_path] ?? {};
      for (const destPath of Object.keys(linksObj)) {
        const target = byPath.get(destPath.toLowerCase());
        if (target) addEdge(nd.id, target.id, "references", { origin: "wikilink" });
      }
    }

    for (const ed of edges) {
      const s = byId.get(ed.source.toLowerCase());
      const t = byId.get(ed.target.toLowerCase());
      if (s) s.degree++;
      if (t) t.degree++;
    }

    return { nodes, edges, byId, byPath };
  }

  getGraphSnapshot(hideBoilerplate = true): GraphSnapshot {
    const { nodes, edges } = this.readAllNodes({ hideBoilerplate });
    const domainColors: Record<string, string> = {};
    for (const [k, v] of Object.entries(DOMAIN_META)) {
      domainColors[k] = v.color;
    }
    return {
      nodes,
      edges,
      node_count: nodes.length,
      edge_count: edges.length,
      domain_colors: domainColors,
    };
  }

  getResearchTree(projectId = "project-phi"): ResearchTreeData | null {
    const { nodes } = this.readAllNodes({ hideBoilerplate: true });
    const proj = nodes.find((n) => n.id.toLowerCase() === projectId.toLowerCase());
    if (!proj) return null;

    const msNodes = nodes.filter(
      (n) => n.entity_type === "milestone" && (n.project || "").toLowerCase() === proj.id.toLowerCase()
    );
    const cacheFor = (path: string) => {
      const f = this.app.vault.getAbstractFileByPath(path) as TFile | null;
      return f ? ((this.app.metadataCache.getFileCache(f)?.frontmatter ?? {}) as Record<string, unknown>) : {};
    };

    const treeNodes: ResearchTreeNode[] = msNodes.map((m) => {
      const fm = cacheFor(m.rel_path);
      const st = (m.status || "pending").toLowerCase();
      const vis = STATUS_VISUALS[st] ?? STATUS_VISUALS.pending;
      const ev = m.evidence ?? [];
      return {
        id: m.id,
        title: m.title,
        rel_path: m.rel_path,
        entity_type: "milestone",
        stage_order: typeof fm.stage_order === "number" ? fm.stage_order : undefined,
        stage: typeof fm.stage === "string" ? fm.stage : undefined,
        status: st,
        status_label: vis.label,
        status_color: vis.color,
        status_symbol: vis.symbol,
        weight: m.weight ?? 0,
        validated: m.validated && st === "validated" && ev.length > 0,
        evidence: ev,
        dependencies: m.dependencies ?? [],
        updated: m.updated,
        level: 0,
      };
    });

    treeNodes.sort((a, b) => (a.stage_order ?? 999) - (b.stage_order ?? 999) || a.id.localeCompare(b.id));
    const mapById = new Map(treeNodes.map((n) => [n.id, n]));
    const depth = new Map<string, number>();
    const calcDepth = (id: string, vis: Set<string>): number => {
      if (depth.has(id)) return depth.get(id)!;
      if (vis.has(id)) return 0;
      vis.add(id);
      const nd = mapById.get(id);
      const parents = (nd?.dependencies ?? []).filter((d) => mapById.has(d));
      const d = parents.length ? 1 + Math.max(...parents.map((p) => calcDepth(p, vis))) : 0;
      vis.delete(id);
      depth.set(id, d);
      return d;
    };
    const edges: Array<{ source: string; target: string; relation: string }> = [];
    for (const nd of treeNodes) {
      nd.level = calcDepth(nd.id, new Set());
      for (const dep of nd.dependencies) {
        if (mapById.has(dep)) {
          edges.push({ source: dep, target: nd.id, relation: "depends_on" });
        }
      }
    }

    const annotations = nodes
      .filter(
        (n) =>
          (n.entity_type === "contradiction" || n.entity_type === "open-question") &&
          (n.project || "").toLowerCase() === proj.id.toLowerCase()
      )
      .map((c) => ({
        id: c.id,
        title: c.title,
        rel_path: c.rel_path,
        entity_type: c.entity_type,
        status: c.status || "pending",
        status_color: c.entity_type === "contradiction" ? "#EF4444" : "#F59E0B",
        updated: c.updated,
      }));

    return {
      ok: true,
      project_id: proj.id,
      title: proj.title,
      rel_path: proj.rel_path,
      progress: computeProgress(treeNodes),
      nodes: treeNodes,
      annotations,
      edges,
      has_cycles: false,
    };
  }

  getCompetencyTree(domain?: string): CompetencyTreeData {
    const { nodes } = this.readAllNodes({ hideBoilerplate: true });
    const comps = nodes.filter(
      (n) => n.entity_type === "competency" && (!domain || n.domain === domain.toLowerCase())
    );
    const byId = new Map(comps.map((c) => [c.id, c]));
    const depth = new Map<string, number>();
    const calcLvl = (id: string, vis: Set<string>): number => {
      if (depth.has(id)) return depth.get(id)!;
      if (vis.has(id)) return 0;
      vis.add(id);
      const nd = byId.get(id);
      const ps = (nd?.prerequisites ?? []).filter((p) => byId.has(p));
      const d = ps.length ? 1 + Math.max(...ps.map((p) => calcLvl(p, vis))) : 0;
      vis.delete(id);
      depth.set(id, d);
      return d;
    };

    const treeNodes: CompetencyTreeNode[] = [];
    const edges: Array<{ source: string; target: string; relation: string }> = [];
    for (const c of comps) {
      const f = this.app.vault.getAbstractFileByPath(c.rel_path) as TFile | null;
      const fm = (f ? this.app.metadataCache.getFileCache(f)?.frontmatter ?? {} : {}) as Record<string, unknown>;
      const ev = c.evidence ?? [];
      const acquired = c.validated && c.status === "validated" && ev.length > 0;
      const prereqs = c.prerequisites ?? [];
      const unmet = prereqs.filter((pid) => {
        const pn = byId.get(pid);
        return pn ? !(pn.validated && pn.status === "validated" && (pn.evidence?.length ?? 0) > 0) : false;
      });
      for (const p of prereqs) {
        if (byId.has(p)) edges.push({ source: p, target: c.id, relation: "requires" });
      }
      treeNodes.push({
        id: c.id,
        title: c.title,
        rel_path: c.rel_path,
        domain: c.domain,
        track: typeof fm.track === "string" ? fm.track : "",
        status: c.status || "pending",
        acquired,
        ready_to_study: !acquired && unmet.length === 0,
        prerequisites: prereqs,
        unmet_prerequisites: unmet,
        learning_objectives: Array.isArray(fm.learning_objectives) ? fm.learning_objectives.map(String) : [],
        evidence: ev,
        review_date: typeof fm.review_date === "string" ? fm.review_date : "",
        level: calcLvl(c.id, new Set()),
      });
    }
    treeNodes.sort((a, b) => a.track.localeCompare(b.track) || a.level - b.level || a.title.localeCompare(b.title));
    const ready = treeNodes.filter((n) => n.ready_to_study).slice(0, 6);
    return {
      ok: true,
      domain: domain || "all",
      total_competencies: treeNodes.length,
      acquired_competencies: treeNodes.filter((n) => n.acquired).length,
      nodes: treeNodes,
      edges,
      recommended_next: ready.map((n) => ({ id: n.id, title: n.title, track: n.track, rel_path: n.rel_path })),
      evidence_policy: "Modo local Obsidian: el dominio requiere evidencias verificadas.",
    };
  }

  async getDashboardSummary(): Promise<DashboardSummary> {
    const { nodes, edges } = this.readAllNodes({ hideBoilerplate: true });
    const research = nodes.filter((n) => n.entity_type === "research-project");
    const projects = nodes.filter((n) => n.entity_type === "project");
    const toProjItem = (p: ArchiveNode) => {
      const tree = this.getResearchTree(p.id);
      const prog: ProgressSummary = tree?.progress ?? {
        progress_pct: null,
        validated_weight: 0,
        total_weight: 0,
        validated_milestones: 0,
        total_milestones: 0,
        by_status: {},
        disclaimer: "",
      };
      return {
        project_id: p.id,
        title: p.title,
        rel_path: p.rel_path,
        entity_type: p.entity_type,
        domain: p.domain,
        status: p.status || "active",
        updated: p.updated,
        progress: prog,
        contradictions_count: nodes.filter((n) => n.entity_type === "contradiction" && n.project === p.id).length,
        open_questions_count: nodes.filter((n) => n.entity_type === "open-question" && n.project === p.id).length,
      };
    };

    const compTree = this.getCompetencyTree();
    const recentDocs = [...nodes]
      .sort((a, b) => (b.updated || "").localeCompare(a.updated || ""))
      .slice(0, 12)
      .map((n) => ({
        note_id: n.id,
        title: n.title,
        rel_path: n.rel_path,
        domain: n.domain,
        entity_type: n.entity_type,
        updated: n.updated,
      }));

    // Tareas pendientes reales desde checkboxes Obsidian cache (`listItems` con `task`)
    const priorityTasks: DashboardSummary["priority_tasks"] = [];
    for (const nd of nodes) {
      const f = this.app.vault.getAbstractFileByPath(nd.rel_path) as TFile | null;
      if (!f) continue;
      const cache = this.app.metadataCache.getFileCache(f);
      const listItems = cache?.listItems ?? [];
      const tasks = listItems.filter((it) => it.task === " ");
      if (tasks.length) {
        const content = await this.app.vault.cachedRead(f);
        const lines = content.split(/\r?\n/);
        for (const t of tasks) {
          const ln = lines[t.position.start.line] ?? "";
          const txt = ln.replace(/^\s*[-*]\s+\[\s\]\s*/, "").trim();
          if (txt) {
            priorityTasks.push({
              task_key: `${nd.id}#${t.position.start.line}`,
              note_id: nd.id,
              rel_path: nd.rel_path,
              project: nd.project || "",
              domain: nd.domain,
              text: txt,
              completed: false,
              priority: /urgente|cr[ií]tic|prioritari|alta/i.test(txt) ? "high" : "normal",
            });
          }
        }
      }
    }

    return {
      ok: true,
      vault_name: this.app.vault.getName(),
      seraph_connected: false,
      obsidian_connected: true,
      active_research: research.map(toProjItem),
      active_projects: projects.map(toProjItem),
      priority_tasks: priorityTasks.slice(0, 20),
      pending_milestones: nodes
        .filter((n) => n.entity_type === "milestone" && !n.validated && n.status !== "discarded")
        .map((m) => ({
          note_id: m.id,
          title: m.title,
          rel_path: m.rel_path,
          project: m.project || "",
          status: m.status || "pending",
          weight: m.weight ?? 0,
          updated: m.updated,
        })),
      contradictions: nodes
        .filter((n) => n.entity_type === "contradiction" || n.entity_type === "open-question")
        .map((c) => ({
          note_id: c.id,
          title: c.title,
          rel_path: c.rel_path,
          project: c.project || "",
          status: c.status || "pending",
          entity_type: c.entity_type,
          updated: c.updated,
        })),
      recent_sessions: nodes
        .filter((n) => n.entity_type === "study-session")
        .sort((a, b) => (b.updated || "").localeCompare(a.updated || ""))
        .slice(0, 8)
        .map((s) => ({
          note_id: s.id,
          title: s.title,
          rel_path: s.rel_path,
          project: s.project || "",
          updated: s.updated,
        })),
      developing_competencies: compTree.nodes.filter((c) => !c.acquired).slice(0, 12),
      recent_documents: recentDocs,
      graph_stats: {
        substantive_nodes: nodes.length,
        relations: edges.length,
        broken_links: 0,
      },
    };
  }

  getTimeline(): TimelineItem[] {
    const { nodes } = this.readAllNodes({ hideBoilerplate: true });
    return nodes
      .map((n) => ({
        id: n.id,
        title: n.title,
        rel_path: n.rel_path,
        domain: n.domain,
        color: n.color,
        entity_type: n.entity_type,
        status: n.status || "",
        project: n.project,
        date: n.updated || n.created || "",
      }))
      .filter((x) => Boolean(x.date))
      .sort((a, b) => b.date.localeCompare(a.date) || a.title.localeCompare(b.title));
  }

  localSearch(query: string): ArchiveNode[] {
    const q = query.trim().toLowerCase();
    const { nodes } = this.readAllNodes({ hideBoilerplate: true });
    if (!q) return nodes.slice(0, 20);
    return nodes
      .filter(
        (n) =>
          n.title.toLowerCase().includes(q) ||
          n.rel_path.toLowerCase().includes(q) ||
          n.domain.toLowerCase().includes(q) ||
          n.entity_type.toLowerCase().includes(q) ||
          n.id.toLowerCase().includes(q)
      )
      .slice(0, 25);
  }
}
