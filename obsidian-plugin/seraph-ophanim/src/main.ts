import { App, Notice, Plugin, PluginSettingTab, Setting, TAbstractFile, WorkspaceLeaf } from "obsidian";
import { OphanimView, VIEW_TYPE_OPHANIM } from "./ophanimView";
import { SeraphArchiveClient, SeraphEventMessage } from "./seraphClient";
import { ArchiveViewMode, DEFAULT_SETTINGS, OphanimPluginSettings } from "./types";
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

    this.addRibbonIcon("eye", "Abrir SERAPH Neural Archive — Ophanim", () => {
      void this.activateView("ophanim");
    });

    this.addCommand({
      id: "open-ophanim-dashboard",
      name: "Abrir Dashboard Cognitivo Ophanim",
      callback: () => void this.activateView("ophanim"),
    });

    this.addCommand({
      id: "open-ophanim-graph",
      name: "Abrir Knowledge Graph Semántico",
      callback: () => void this.activateView("graph"),
    });

    this.addCommand({
      id: "open-research-tree",
      name: "Abrir Research Tree (Árbol de Investigación)",
      callback: () => void this.activateView("research-tree"),
    });

    this.addCommand({
      id: "open-competency-tree",
      name: "Abrir Competency Tree (Árbol de Competencias)",
      callback: () => void this.activateView("competency-tree"),
    });

    this.addCommand({
      id: "open-timeline",
      name: "Abrir Línea Temporal del Archivo",
      callback: () => void this.activateView("timeline"),
    });

    this.addCommand({
      id: "sync-seraph-archive",
      name: "Sincronizar Neural Archive con SERAPH",
      callback: async () => {
        const res = await this.client.syncVault(true);
        if (res?.ok) {
          new Notice("SERAPH Neural Archive reindexado correctamente.");
        } else {
          new Notice("SERAPH desconectado; vista local actualizada desde Obsidian.");
        }
        for (const v of this.getOpenOphanimViews()) {
          await v.refreshData();
        }
      },
    });

    // Sincronización reactiva ante cambios reales de la bóveda
    const notifyVaultChange = (ev: "create" | "modify" | "delete" | "rename", f: TAbstractFile) => {
      const p = f.path;
      if (!p || p.startsWith(".obsidian/") || p.startsWith(".git/") || p.startsWith(".trash/")) return;
      if (!/\.(md|canvas|base)$/i.test(p)) return;
      this.client.notifyVaultEvent(ev, p);
      for (const v of this.getOpenOphanimViews()) {
        v.scheduleRefresh();
      }
    };

    this.registerEvent(this.app.vault.on("create", (f) => notifyVaultChange("create", f)));
    this.registerEvent(this.app.vault.on("modify", (f) => notifyVaultChange("modify", f)));
    this.registerEvent(this.app.vault.on("delete", (f) => notifyVaultChange("delete", f)));
    this.registerEvent(this.app.vault.on("rename", (f) => notifyVaultChange("rename", f)));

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

  private handleSeraphEvent(msg: SeraphEventMessage): void {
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

    containerEl.createEl("h2", { text: "SERAPH Neural Archive — Ophanim" });

    new Setting(containerEl)
      .setName("URL HTTP de SERAPH")
      .setDesc("Endpoint loopback del motor Neural Archive (por defecto http://127.0.0.1:8765).")
      .addText((text) =>
        text.setValue(this.plugin.settings.seraphHttpUrl).onChange(async (val) => {
          this.plugin.settings.seraphHttpUrl = val.trim() || DEFAULT_SETTINGS.seraphHttpUrl;
          await this.plugin.saveSettings();
        })
      );

    new Setting(containerEl)
      .setName("URL WebSocket de SERAPH")
      .setDesc("Canal de sincronización bidireccional en tiempo real.")
      .addText((text) =>
        text.setValue(this.plugin.settings.seraphWsUrl).onChange(async (val) => {
          this.plugin.settings.seraphWsUrl = val.trim() || DEFAULT_SETTINGS.seraphWsUrl;
          await this.plugin.saveSettings();
        })
      );

    new Setting(containerEl)
      .setName("Token local manual (opcional)")
      .setDesc(
        "Si se deja vacío, Ophanim lee automáticamente el token seguro de %LOCALAPPDATA%\\Seraph-PC\\neural_archive\\archive_token.key."
      )
      .addText((text) =>
        text.setValue(this.plugin.settings.authToken).onChange(async (val) => {
          this.plugin.settings.authToken = val.trim();
          await this.plugin.saveSettings();
          this.plugin.client.connectWebSocket();
        })
      );

    new Setting(containerEl)
      .setName("Abrir Dashboard Ophanim al iniciar Obsidian")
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
      .setName("Máximo de nodos renderizados simultáneamente")
      .setDesc("Protege los FPS en bóvedas grandes.")
      .addSlider((sl) =>
        sl
          .setLimits(60, 360, 20)
          .setValue(this.plugin.settings.maxRenderedNodes)
          .setDynamicTooltip()
          .onChange(async (val) => {
            this.plugin.settings.maxRenderedNodes = val;
            await this.plugin.saveSettings();
          })
      );
  }
}
