/**
 * Cliente HTTP + WebSocket autenticado orientado a eventos para SERAPH Neural Archive Engine.
 * - Reconexión rápida (< 4 s) con replay `since_seq` tras desconexión.
 * - Deduplicación por `event_id` para evitar bucles Obsidian <-> SERAPH.
 * - Propagación bidireccional de `workspace_context` y `vault_event`.
 * - Diagnóstico explícito cuando SERAPH Runtime está apagado o el token falta.
 */
import { requestUrl } from "obsidian";
import type {
  ArchiveEventEnvelope,
  CompetencyTreeData,
  DashboardSummary,
  GraphSnapshot,
  OphanimPluginSettings,
  ResearchTreeData,
  TimelineItem,
} from "./types";

export type SeraphEventMessage = ArchiveEventEnvelope;

export interface ConnectionDiagnostic {
  connected: boolean;
  reason: string;
  tokenFound: boolean;
  httpUrl: string;
  wsUrl: string;
  lastSeq: number;
  lastSyncUtc: string;
}

export function discoverLocalArchiveToken(): string {
  try {
    // Disponible en Obsidian Desktop (Electron); nunca obligatorio en entorno sin FS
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
  private heartbeatTimer: number | null = null;
  private backoffMs = 1000;
  private disposed = false;
  private seenEventIds: Set<string> = new Set();

  public connected = false;
  public lastSeq = 0;
  public lastSyncUtc = "";
  public lastDiagnostic = "Inicializando conexión local…";

  constructor(
    private getSettings: () => OphanimPluginSettings,
    private onStatusChange: (connected: boolean, info?: string) => void,
    private onEvent: (msg: ArchiveEventEnvelope) => void
  ) {}

  resolveToken(): string {
    const manual = (this.getSettings().authToken || "").trim();
    if (manual.length >= 16) return manual;
    return discoverLocalArchiveToken();
  }

  getDiagnostic(): ConnectionDiagnostic {
    const tok = this.resolveToken();
    return {
      connected: this.connected,
      reason: this.lastDiagnostic,
      tokenFound: tok.length >= 16,
      httpUrl: this.baseHttp(),
      wsUrl: this.getSettings().seraphWsUrl || "ws://127.0.0.1:8765/ws/archive",
      lastSeq: this.lastSeq,
      lastSyncUtc: this.lastSyncUtc,
    };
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

  private updateStatus(connected: boolean, reason: string): void {
    const changed = this.connected !== connected || this.lastDiagnostic !== reason;
    this.connected = connected;
    this.lastDiagnostic = reason;
    if (changed) {
      this.onStatusChange(connected, reason);
    }
  }

  private async reqJson<T>(method: "GET" | "POST" | "PATCH", route: string, body?: unknown): Promise<T | null> {
    const tok = this.resolveToken();
    if (!tok) {
      this.updateStatus(false, "Token local no encontrado (inicia SERAPH Runtime una vez)");
      return null;
    }
    const payloadStr = body !== undefined ? JSON.stringify(body) : undefined;
    const hdrs = this.headers();

    // En Obsidian Desktop (Electron), usar `http` nativo directo a loopback evita que proxies del sistema (p. ej. 127.0.0.1:60436) bloqueen 127.0.0.1
    try {
      const fullUrl = new URL(`${this.baseHttp()}${route}`);
      if (fullUrl.protocol === "http:" && (fullUrl.hostname === "127.0.0.1" || fullUrl.hostname === "localhost")) {
        // eslint-disable-next-line @typescript-eslint/no-var-requires
        const httpMod = require("http") as typeof import("http");
        const directRes = await new Promise<{ status: number; text: string }>((resolve, reject) => {
          const req = httpMod.request(
            {
              hostname: fullUrl.hostname,
              port: Number(fullUrl.port || 80),
              path: `${fullUrl.pathname}${fullUrl.search}`,
              method,
              headers: payloadStr
                ? { ...hdrs, "Content-Length": String(Buffer.byteLength(payloadStr, "utf-8")) }
                : hdrs,
              timeout: 4500,
            },
            (res) => {
              const chunks: Buffer[] = [];
              res.on("data", (c: Buffer) => chunks.push(c));
              res.on("end", () => {
                resolve({ status: res.statusCode ?? 0, text: Buffer.concat(chunks).toString("utf-8") });
              });
            }
          );
          req.on("timeout", () => {
            req.destroy(new Error("timeout"));
          });
          req.on("error", reject);
          if (payloadStr) req.write(payloadStr);
          req.end();
        });
        if (directRes.status >= 200 && directRes.status < 300) {
          this.updateStatus(true, "SERAPH sincronizado en vivo");
          return JSON.parse(directRes.text) as T;
        }
        if (directRes.status === 401 || directRes.status === 403) {
          this.updateStatus(false, `Autenticación rechazada (HTTP ${directRes.status})`);
        } else {
          this.updateStatus(false, `SERAPH respondió HTTP ${directRes.status}`);
        }
        return null;
      }
    } catch {
      // Si el módulo http no está disponible o falla la conexión loopback, caer a requestUrl / modo autónomo
    }

    try {
      const resp = await requestUrl({
        url: `${this.baseHttp()}${route}`,
        method,
        headers: hdrs,
        body: payloadStr,
        throw: false,
      });
      if (resp.status >= 200 && resp.status < 300) {
        this.updateStatus(true, "SERAPH sincronizado en vivo");
        return resp.json as T;
      }
      if (resp.status === 401 || resp.status === 403) {
        this.updateStatus(false, `Autenticación rechazada (HTTP ${resp.status})`);
      } else {
        this.updateStatus(false, `SERAPH respondió HTTP ${resp.status}`);
      }
      return null;
    } catch {
      this.updateStatus(false, "SERAPH Runtime inactivo en 127.0.0.1:8765 (modo autónomo)");
      return null;
    }
  }

  async checkHealth(): Promise<boolean> {
    const res = await this.reqJson<{ ok?: boolean }>("GET", "/api/archive/health");
    return Boolean(res?.ok);
  }

  connectWebSocket(): void {
    if (this.disposed) return;
    if (this.ws && (this.ws.readyState === WebSocket.OPEN || this.ws.readyState === WebSocket.CONNECTING)) {
      return;
    }
    const tok = this.resolveToken();
    if (!tok) {
      this.updateStatus(false, "Token local pendiente (inicia SERAPH Runtime)");
      this.scheduleReconnect();
      return;
    }
    const wsBase = (this.getSettings().seraphWsUrl || "ws://127.0.0.1:8765/ws/archive").replace(/\?.*$/, "");
    const url = `${wsBase}?token=${encodeURIComponent(tok)}&client=obsidian&since_seq=${this.lastSeq}`;
    try {
      const sock = new WebSocket(url);
      this.ws = sock;
      sock.onopen = () => {
        this.backoffMs = 1000;
        this.updateStatus(true, "SERAPH sincronizado en vivo");
        this.startHeartbeat();
      };
      sock.onmessage = (ev) => {
        try {
          const msg = JSON.parse(String(ev.data)) as ArchiveEventEnvelope;
          if (msg.type === "pong") return;
          if (msg.type === "hello") {
            if (typeof msg.current_seq === "number" && msg.current_seq > this.lastSeq) {
              this.lastSeq = msg.current_seq;
            }
            if (msg.last_sync_utc) this.lastSyncUtc = msg.last_sync_utc;
            this.onEvent(msg);
            return;
          }
          if (msg.event_id) {
            if (this.seenEventIds.has(msg.event_id)) return;
            this.seenEventIds.add(msg.event_id);
            if (this.seenEventIds.size > 500) {
              const first = this.seenEventIds.values().next().value;
              if (first) this.seenEventIds.delete(first);
            }
          }
          if (typeof msg.seq === "number" && msg.seq > this.lastSeq) {
            this.lastSeq = msg.seq;
          }
          if (msg.ts_utc) this.lastSyncUtc = msg.ts_utc;
          this.onEvent(msg);
        } catch {
          // Ignorar tramas malformadas
        }
      };
      sock.onclose = () => {
        this.ws = null;
        this.stopHeartbeat();
        this.updateStatus(false, "SERAPH Runtime desconectado (reintentando < 4s)");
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

  private startHeartbeat(): void {
    this.stopHeartbeat();
    this.heartbeatTimer = window.setInterval(() => {
      if (this.ws && this.ws.readyState === WebSocket.OPEN) {
        try {
          this.ws.send(JSON.stringify({ type: "ping" }));
        } catch {
          // Ignorar
        }
      }
    }, 15000);
  }

  private stopHeartbeat(): void {
    if (this.heartbeatTimer !== null) {
      window.clearInterval(this.heartbeatTimer);
      this.heartbeatTimer = null;
    }
  }

  private scheduleReconnect(): void {
    if (this.disposed || this.reconnectTimer !== null) return;
    const wait = this.backoffMs;
    // Reconexión rápida acotada a 4 s (objetivo Sección 11.3: < 5 s)
    this.backoffMs = Math.min(4000, Math.round(this.backoffMs * 1.4));
    this.reconnectTimer = window.setTimeout(() => {
      this.reconnectTimer = null;
      this.connectWebSocket();
    }, wait);
  }

  dispose(): void {
    this.disposed = true;
    this.stopHeartbeat();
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

  notifyVaultEvent(event: "create" | "modify" | "delete" | "rename", relPath: string, oldPath = ""): void {
    const payload = { type: "vault_event", event, rel_path: relPath, old_path: oldPath };
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      try {
        this.ws.send(JSON.stringify(payload));
        return;
      } catch {
        // fallback HTTP
      }
    }
    void this.reqJson("POST", "/api/archive/obsidian-event", { event, rel_path: relPath, old_path: oldPath });
  }

  sendWorkspaceContext(context: Record<string, unknown>): void {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      try {
        this.ws.send(JSON.stringify({ type: "workspace_context", context }));
        return;
      } catch {
        // fallback HTTP
      }
    }
    if (this.connected) {
      void this.reqJson("POST", "/api/archive/workspace-context", context);
    }
  }

  sendNoteOpenAck(ack: Record<string, unknown>): void {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      try {
        this.ws.send(JSON.stringify({ type: "note_open_ack", ack }));
        return;
      } catch {
        // fallback HTTP
      }
    }
    void this.reqJson("POST", "/api/archive/notes/open-ack", ack);
  }

  sendActiveNoteReport(report: Record<string, unknown>): void {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      try {
        this.ws.send(JSON.stringify({ type: "active_note_report", report }));
        return;
      } catch {
        // fallback HTTP
      }
    }
    if (this.connected) {
      void this.reqJson("POST", "/api/archive/notes/active-report", report);
    }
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

  async getTimeline(filter?: Record<string, string> | null): Promise<{
    ok: boolean;
    items: TimelineItem[];
    filter?: Record<string, string>;
    filter_applied?: boolean;
    initial_state_only?: boolean;
  } | null> {
    const params = new URLSearchParams({ limit: "160" });
    if (filter) {
      for (const k of ["project_id", "note_id", "domain", "entity_type", "relation", "date_from", "date_to", "status"]) {
        const v = String(filter[k] || "").trim();
        if (v) params.set(k, v);
      }
    }
    return this.reqJson("GET", `/api/archive/timeline?${params.toString()}`);
  }

  async getRecentEvents(sinceSeq = 0, limit = 60): Promise<{ ok: boolean; events: ArchiveEventEnvelope[] } | null> {
    return this.reqJson("GET", `/api/archive/events?since_seq=${sinceSeq}&limit=${limit}`);
  }

  async getDiagnostics(): Promise<Record<string, unknown> | null> {
    return this.reqJson("GET", "/api/archive/diagnostics");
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

  async createResearchLine(payload: Record<string, unknown>): Promise<Record<string, unknown> | null> {
    return this.reqJson("POST", "/api/archive/research-lines", payload);
  }

  async createMilestone(projectId: string, payload: Record<string, unknown>): Promise<Record<string, unknown> | null> {
    return this.reqJson("POST", `/api/archive/projects/${encodeURIComponent(projectId)}/milestones`, payload);
  }

  async updateMilestone(milestoneId: string, payload: Record<string, unknown>): Promise<Record<string, unknown> | null> {
    return this.reqJson("PATCH", `/api/archive/milestones/${encodeURIComponent(milestoneId)}`, payload);
  }

  async reopenMilestone(milestoneId: string, reason: string): Promise<Record<string, unknown> | null> {
    return this.reqJson("POST", `/api/archive/milestones/${encodeURIComponent(milestoneId)}/reopen`, { reason });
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
