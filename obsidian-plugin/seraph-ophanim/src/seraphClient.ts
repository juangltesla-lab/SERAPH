/**
 * Cliente HTTP + WebSocket autenticado para comunicación bidireccional con SERAPH Neural Archive Engine.
 * Funciona de forma resiliente: si SERAPH está apagado, mantiene el estado offline limpio y reintenta con backoff.
 */
import { requestUrl } from "obsidian";
import type {
  CompetencyTreeData,
  DashboardSummary,
  GraphSnapshot,
  OphanimPluginSettings,
  ResearchTreeData,
  TimelineItem,
} from "./types";

export interface SeraphEventMessage {
  seq?: number;
  type: string;
  ts?: number;
  payload?: Record<string, unknown>;
  vault_name?: string;
  obsidian_connected?: boolean;
}

export function discoverLocalArchiveToken(): string {
  try {
    // Disponible únicamente en Obsidian Desktop (Electron); nunca requerido en entorno restringido
    // eslint-disable-next-line @typescript-eslint/no-var-requires
    const fs = require("fs") as typeof import("fs");
    // eslint-disable-next-line @typescript-eslint/no-var-requires
    const path = require("path") as typeof import("path");
    // eslint-disable-next-line @typescript-eslint/no-var-requires
    const os = require("os") as typeof import("os");

    const localApp = process.env.LOCALAPPDATA || path.join(os.homedir(), "AppData", "Local");
    const homeBase = process.env.SERAPH_HOME || path.join(localApp, "Seraph-PC");
    const candidates = [
      path.join(homeBase, "neural_archive", "archive_token.key"),
      path.join(os.homedir(), ".local", "share", "Seraph-PC", "neural_archive", "archive_token.key"),
    ];
    for (const p of candidates) {
      if (fs.existsSync(p)) {
        const tok = fs.readFileSync(p, "utf-8").trim();
        if (tok.length >= 16) return tok;
      }
    }
  } catch {
    // Entorno sin acceso directo al sistema de archivos
  }
  return "";
}

export class SeraphArchiveClient {
  private ws: WebSocket | null = null;
  private reconnectTimer: number | null = null;
  private backoffMs = 2000;
  private disposed = false;
  public connected = false;

  constructor(
    private getSettings: () => OphanimPluginSettings,
    private onStatusChange: (connected: boolean, info?: string) => void,
    private onEvent: (msg: SeraphEventMessage) => void
  ) {}

  resolveToken(): string {
    const manual = (this.getSettings().authToken || "").trim();
    if (manual.length >= 16) return manual;
    return discoverLocalArchiveToken();
  }

  private headers(): Record<string, string> {
    const tok = this.resolveToken();
    const h: Record<string, string> = { "Content-Type": "application/json" };
    if (tok) h["X-Seraph-Archive-Token"] = tok;
    return h;
  }

  private baseHttp(): string {
    return (this.getSettings().seraphHttpUrl || "http://127.0.0.1:8765").replace(/\/+$/, "");
  }

  private async reqJson<T>(method: "GET" | "POST" | "PATCH", route: string, body?: unknown): Promise<T | null> {
    const tok = this.resolveToken();
    if (!tok) return null;
    try {
      const resp = await requestUrl({
        url: `${this.baseHttp()}${route}`,
        method,
        headers: this.headers(),
        body: body !== undefined ? JSON.stringify(body) : undefined,
        throw: false,
      });
      if (resp.status >= 200 && resp.status < 300) {
        if (!this.connected) {
          this.connected = true;
          this.onStatusChange(true);
        }
        return resp.json as T;
      }
      return null;
    } catch {
      if (this.connected) {
        this.connected = false;
        this.onStatusChange(false, "SERAPH sin conexión (modo autónomo Obsidian)");
      }
      return null;
    }
  }

  async checkHealth(): Promise<boolean> {
    const res = await this.reqJson<{ ok?: boolean }>("GET", "/api/archive/health");
    const ok = Boolean(res?.ok);
    this.connected = ok;
    this.onStatusChange(ok, ok ? "SERAPH sincronizado" : "SERAPH desconectado (modo local)");
    return ok;
  }

  connectWebSocket(): void {
    if (this.disposed) return;
    if (this.ws && (this.ws.readyState === WebSocket.OPEN || this.ws.readyState === WebSocket.CONNECTING)) {
      return;
    }
    const tok = this.resolveToken();
    if (!tok) {
      this.connected = false;
      this.onStatusChange(false, "Token local pendiente");
      this.scheduleReconnect();
      return;
    }
    const wsBase = (this.getSettings().seraphWsUrl || "ws://127.0.0.1:8765/ws/archive").replace(/\?.*$/, "");
    const url = `${wsBase}?token=${encodeURIComponent(tok)}&client=obsidian`;
    try {
      const sock = new WebSocket(url);
      this.ws = sock;
      sock.onopen = () => {
        this.backoffMs = 2000;
        this.connected = true;
        this.onStatusChange(true, "SERAPH sincronizado en vivo");
      };
      sock.onmessage = (ev) => {
        try {
          const msg = JSON.parse(String(ev.data)) as SeraphEventMessage;
          this.onEvent(msg);
        } catch {
          // Ignorar tramas malformadas
        }
      };
      sock.onclose = () => {
        this.ws = null;
        if (this.connected) {
          this.connected = false;
          this.onStatusChange(false, "SERAPH desconectado (reintentando)");
        }
        this.scheduleReconnect();
      };
      sock.onerror = () => {
        try {
          sock.close();
        } catch {
          // Ignorar
        }
      };
    } catch {
      this.scheduleReconnect();
    }
  }

  private scheduleReconnect(): void {
    if (this.disposed || this.reconnectTimer !== null) return;
    const wait = this.backoffMs;
    this.backoffMs = Math.min(20000, Math.round(this.backoffMs * 1.5));
    this.reconnectTimer = window.setTimeout(() => {
      this.reconnectTimer = null;
      this.connectWebSocket();
    }, wait);
  }

  dispose(): void {
    this.disposed = true;
    if (this.reconnectTimer !== null) {
      window.clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
    if (this.ws) {
      try {
        this.ws.close();
      } catch {
        // Ignorar
      }
      this.ws = null;
    }
  }

  notifyVaultEvent(event: "create" | "modify" | "delete" | "rename", relPath: string): void {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      try {
        this.ws.send(JSON.stringify({ type: "vault_event", event, rel_path: relPath }));
        return;
      } catch {
        // fallback HTTP
      }
    }
    void this.reqJson("POST", "/api/archive/obsidian-event", { event, rel_path: relPath });
  }

  async getDashboard(): Promise<DashboardSummary | null> {
    return this.reqJson<DashboardSummary>("GET", "/api/archive/dashboard");
  }

  async getGraph(includeBoiler = false): Promise<GraphSnapshot | null> {
    return this.reqJson<GraphSnapshot>(
      "GET",
      `/api/archive/graph?include_index_boiler=${includeBoiler ? "true" : "false"}`
    );
  }

  async getResearchTree(projectId: string): Promise<ResearchTreeData | null> {
    return this.reqJson<ResearchTreeData>(
      "GET",
      `/api/archive/projects/${encodeURIComponent(projectId)}/tree`
    );
  }

  async getCompetencies(domain?: string): Promise<CompetencyTreeData | null> {
    const q = domain ? `?domain=${encodeURIComponent(domain)}` : "";
    return this.reqJson<CompetencyTreeData>("GET", `/api/archive/competencies${q}`);
  }

  async getTimeline(): Promise<{ ok: boolean; items: TimelineItem[] } | null> {
    return this.reqJson("GET", "/api/archive/timeline?limit=120");
  }

  async searchHybrid(query: string, filters?: Record<string, string>): Promise<{
    ok: boolean;
    results: Array<{
      note_id: string;
      rel_path: string;
      title: string;
      domain: string;
      entity_type: string;
      status: string;
      hybrid_score: number;
      snippet: string;
      scores?: { fts: number; semantic: number; graph: number; property: number };
    }>;
  } | null> {
    return this.reqJson("POST", "/api/archive/search", { query, filters, limit: 15 });
  }

  async syncVault(forceFull = false): Promise<Record<string, unknown> | null> {
    return this.reqJson("POST", "/api/archive/sync", { force_full: forceFull });
  }

  async createNote(payload: Record<string, unknown>): Promise<Record<string, unknown> | null> {
    return this.reqJson("POST", "/api/archive/notes", payload);
  }

  async createMilestone(projectId: string, payload: Record<string, unknown>): Promise<Record<string, unknown> | null> {
    return this.reqJson("POST", `/api/archive/projects/${encodeURIComponent(projectId)}/milestones`, payload);
  }

  async updateMilestone(milestoneId: string, payload: Record<string, unknown>): Promise<Record<string, unknown> | null> {
    return this.reqJson("PATCH", `/api/archive/milestones/${encodeURIComponent(milestoneId)}`, payload);
  }

  async registerContradiction(projectId: string, payload: Record<string, unknown>): Promise<Record<string, unknown> | null> {
    return this.reqJson("POST", `/api/archive/projects/${encodeURIComponent(projectId)}/contradictions`, payload);
  }

  async linkEntities(payload: Record<string, unknown>): Promise<Record<string, unknown> | null> {
    return this.reqJson("POST", "/api/archive/relations", payload);
  }

  async recordCompetencyEvidence(competencyId: string, payload: Record<string, unknown>): Promise<Record<string, unknown> | null> {
    return this.reqJson("POST", `/api/archive/competencies/${encodeURIComponent(competencyId)}/evidence`, payload);
  }
}
