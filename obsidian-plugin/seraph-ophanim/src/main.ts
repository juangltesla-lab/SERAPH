import { App, Notice, Plugin, PluginSettingTab, Setting, TAbstractFile, WorkspaceLeaf } from "obsidian";
import { OphanimView, VIEW_TYPE_OPHANIM } from "./ophanimView";
import { SeraphArchiveClient } from "./seraphClient";
import {
  ArchiveEventEnvelope,
  ArchiveViewMode,
  DEFAULT_SETTINGS,
  GraphicsQuality,
  OphanimPluginSettings,
} from "./types";
import { LocalVaultReader } from "./vaultReader";

export default class SeraphOphanimPlugin extends Plugin {
  settings: OphanimPluginSettings = { ...DEFAULT_SETTINGS };
  vaultReader!: LocalVaultReader;
  client!: SeraphArchiveClient;

  async onload(): Promise<void> {
    await this.loadSettings();

    this.vaultReader = new LocalVaultReader(this.app);
    this.client = new SeraphArchiveClient(
      () => this.settings,
      (connected, info) => this.handleConnectionChange(connected, info),
      (msg) => this.handleSeraphEvent(msg)
    );

    this.registerView(
      VIEW_TYPE_OPHANIM,
      (leaf: WorkspaceLeaf) =>
        new OphanimView(leaf, {
          getSettings: () => this.settings,
          saveSettings: () => this.saveSettings(),
          vaultReader: this.vaultReader,
          client: this.client,
        })
    );

    this.addRibbonIcon("eye", "Abrir SERAPH Ophanim — Cognitive Nexus (3D)", () => {
      void this.activateView("ophanim");
    });

    this.addCommand({
      id: "open-ophanim-dashboard",
      name: "Abrir SERAPH Ophanim 3D (Vista principal)",
      callback: () => void this.activateView("ophanim"),
    });

    this.addCommand({
      id: "open-ophanim-neural-brain",
      name: "Abrir Neural Brain 3D",
      callback: () => void this.activateView("neural-brain"),
    });

    this.addCommand({
      id: "open-ophanim-universe",
      name: "Abrir Knowledge Universe 3D",
      callback: () => void this.activateView("knowledge-universe"),
    });

    this.addCommand({
      id: "open-research-tree",
      name: "Abrir Research Tree 3D (Árbol de Investigación)",
      callback: () => void this.activateView("research-tree"),
    });

    this.addCommand({
      id: "open-competency-tree",
      name: "Abrir Competency Tree 3D (Árbol de Competencias)",
      callback: () => void this.activateView("competency-tree"),
    });

    this.addCommand({
      id: "open-timeline",
      name: "Abrir Timeline 3D del Archivo",
      callback: () => void this.activateView("timeline"),
    });

    this.addCommand({
      id: "sync-seraph-archive",
      name: "Sincronizar Neural Archive con SERAPH",
      callback: async () => {
        const res = await this.client.syncVault(true);
        if (res?.ok) {
          new Notice("SERAPH Neural Archive sincronizado en vivo.");
        } else {
          new Notice("SERAPH Runtime inactivo; vista 3D actualizada desde Obsidian.");
        }
        for (const v of this.getOpenOphanimViews()) {
          await v.refreshData();
        }
      },
    });

    const notifyVaultChange = (ev: "create" | "modify" | "delete" | "rename", f: TAbstractFile, oldPath = "") => {
      const p = f.path;
      if (!p || p.startsWith(".obsidian/") || p.startsWith(".git/") || p.startsWith(".trash/")) return;
      if (!/\.(md|canvas|base)$/i.test(p)) return;
      this.client.notifyVaultEvent(ev, p, oldPath);
      for (const v of this.getOpenOphanimViews()) {
        v.scheduleRefresh();
      }
    };

    this.registerEvent(this.app.vault.on("create", (f) => notifyVaultChange("create", f)));
    this.registerEvent(this.app.vault.on("modify", (f) => notifyVaultChange("modify", f)));
    this.registerEvent(this.app.vault.on("delete", (f) => notifyVaultChange("delete", f)));
    this.registerEvent(this.app.vault.on("rename", (f, oldPath) => notifyVaultChange("rename", f, oldPath)));

    this.addSettingTab(new SeraphOphanimSettingTab(this.app, this));

    this.app.workspace.onLayoutReady(() => {
      this.client.connectWebSocket();
      if (this.settings.openDashboardOnStartup) {
        const existing = this.app.workspace.getLeavesOfType(VIEW_TYPE_OPHANIM);
        if (!existing.length) {
          void this.activateView("ophanim");
        }
      }
    });
  }

  onunload(): void {
    this.client?.dispose();
  }

  async loadSettings(): Promise<void> {
    this.settings = Object.assign({}, DEFAULT_SETTINGS, await this.loadData());
  }

  async saveSettings(): Promise<void> {
    await this.saveData(this.settings);
  }

  private getOpenOphanimViews(): OphanimView[] {
    return this.app.workspace
      .getLeavesOfType(VIEW_TYPE_OPHANIM)
      .map((l) => l.view)
      .filter((v): v is OphanimView => v instanceof OphanimView);
  }

  private handleConnectionChange(connected: boolean, info?: string): void {
    for (const v of this.getOpenOphanimViews()) {
      v.onSeraphStatus(connected, info);
    }
  }

  private handleSeraphEvent(msg: ArchiveEventEnvelope): void {
    const p = msg.payload || {};
    const wantsOphanimForeground =
      msg.type === "workspace.focus_requested" ||
      (msg.type === "open_view" && String(p.view_id || "ophanim").toLowerCase() !== "note");
    if (wantsOphanimForeground) {
      const existing = this.app.workspace.getLeavesOfType(VIEW_TYPE_OPHANIM)[0];
      if (existing) {
        this.app.workspace.revealLeaf(existing);
      } else {
        void this.activateView("ophanim").then(() => {
          for (const v of this.getOpenOphanimViews()) {
            v.onSeraphEvent(msg);
          }
        });
        return;
      }
    }
    for (const v of this.getOpenOphanimViews()) {
      v.onSeraphEvent(msg);
    }
  }

  async activateView(mode: ArchiveViewMode = "ophanim"): Promise<void> {
    const { workspace } = this.app;
    let leaf = workspace.getLeavesOfType(VIEW_TYPE_OPHANIM)[0];
    if (!leaf) {
      leaf = workspace.getLeaf("tab");
      await leaf.setViewState({ type: VIEW_TYPE_OPHANIM, active: true });
    }
    workspace.revealLeaf(leaf);
    if (leaf.view instanceof OphanimView) {
      await leaf.view.setMode(mode);
    }
  }
}

class SeraphOphanimSettingTab extends PluginSettingTab {
  constructor(app: App, private plugin: SeraphOphanimPlugin) {
    super(app, plugin);
  }

  display(): void {
    const { containerEl } = this;
    containerEl.empty();

    containerEl.createEl("h2", { text: "SERAPH Neural Archive — Ophanim Cognitive Nexus" });

    new Setting(containerEl)
      .setName("URL HTTP de SERAPH")
      .setDesc("Endpoint loopback del motor documental (por defecto http://127.0.0.1:8765).")
      .addText((text) =>
        text.setValue(this.plugin.settings.seraphHttpUrl).onChange(async (val) => {
          this.plugin.settings.seraphHttpUrl = val.trim() || DEFAULT_SETTINGS.seraphHttpUrl;
          await this.plugin.saveSettings();
        })
      );

    new Setting(containerEl)
      .setName("URL WebSocket de SERAPH")
      .setDesc("Canal reactivo orientado a eventos.")
      .addText((text) =>
        text.setValue(this.plugin.settings.seraphWsUrl).onChange(async (val) => {
          this.plugin.settings.seraphWsUrl = val.trim() || DEFAULT_SETTINGS.seraphWsUrl;
          await this.plugin.saveSettings();
        })
      );

    new Setting(containerEl)
      .setName("Token local manual (opcional)")
      .setDesc("Vacío para lectura automática desde %LOCALAPPDATA%\\Seraph-PC\\neural_archive\\archive_token.key.")
      .addText((text) =>
        text.setValue(this.plugin.settings.authToken).onChange(async (val) => {
          this.plugin.settings.authToken = val.trim();
          await this.plugin.saveSettings();
          this.plugin.client.connectWebSocket();
        })
      );

    new Setting(containerEl)
      .setName("Nivel de calidad gráfica WebGL")
      .setDesc("Balanced recomendado para equipos con 8 GB de RAM.")
      .addDropdown((dd) =>
        dd
          .addOption("eco", "Eco (bajo consumo / render bajo demanda)")
          .addOption("balanced", "Balanced (escena 3D completa optimizada)")
          .addOption("cinematic", "Cinematic (mayor densidad y halos)")
          .setValue(this.plugin.settings.graphicsQuality)
          .onChange(async (val) => {
            this.plugin.settings.graphicsQuality = val as GraphicsQuality;
            await this.plugin.saveSettings();
          })
      );

    new Setting(containerEl)
      .setName("Modo de animaciones reducidas")
      .addToggle((t) =>
        t.setValue(this.plugin.settings.reducedMotion).onChange(async (val) => {
          this.plugin.settings.reducedMotion = val;
          await this.plugin.saveSettings();
        })
      );

    new Setting(containerEl)
      .setName("Abrir Ophanim al iniciar Obsidian")
      .addToggle((t) =>
        t.setValue(this.plugin.settings.openDashboardOnStartup).onChange(async (val) => {
          this.plugin.settings.openDashboardOnStartup = val;
          await this.plugin.saveSettings();
        })
      );

    new Setting(containerEl)
      .setName("Ocultar nodos repetitivos de Índice / .base")
      .addToggle((t) =>
        t.setValue(this.plugin.settings.hideBoilerplateIndexNodes).onChange(async (val) => {
          this.plugin.settings.hideBoilerplateIndexNodes = val;
          await this.plugin.saveSettings();
        })
      );

    new Setting(containerEl)
      .setName("Límite LOD de nodos renderizados simultáneamente")
      .setDesc("Agrupa/filtra por relevancia al superar el límite.")
      .addSlider((sl) =>
        sl
          .setLimits(200, 10000, 200)
          .setValue(this.plugin.settings.maxRenderedNodes)
          .setDynamicTooltip()
          .onChange(async (val) => {
            this.plugin.settings.maxRenderedNodes = val;
            await this.plugin.saveSettings();
          })
      );
  }
}
