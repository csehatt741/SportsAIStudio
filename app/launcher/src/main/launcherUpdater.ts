import { app, shell } from "electron";
import { autoUpdater } from "electron-updater";
import type { LauncherUpdateInfo, UpdateProgress } from "@shared/ipc";
import { fetchLatestReleaseByPrefix, GITHUB_REPOSITORY, type TaggedRelease } from "./githubReleases";
import { isNewerVersion } from "./semver";

export class LauncherUpdater {
  private latestRelease: TaggedRelease | null = null;
  private downloaded = false;

  constructor(
    private readonly onUpdateChanged: (info: LauncherUpdateInfo | null) => void,
    private readonly onProgress: (progress: UpdateProgress | null) => void,
    private readonly onTerminalOutput: (chunk: string) => void,
  ) {
    autoUpdater.autoDownload = false;
    autoUpdater.autoInstallOnAppQuit = true;

    autoUpdater.on("download-progress", (info) => {
      this.onProgress({
        target: "launcher",
        stage: "downloading",
        percent: Math.round(info.percent),
        message: `Downloading launcher update (${Math.round(info.percent)}%)...`,
      });
    });

    autoUpdater.on("update-downloaded", () => {
      this.downloaded = true;
      this.onProgress({
        target: "launcher",
        stage: "ready",
        percent: 100,
        message: "Launcher update downloaded and ready to install.",
      });
      this.emitInfo();
    });

    autoUpdater.on("error", (err) => {
      this.onProgress({
        target: "launcher",
        stage: "error",
        percent: null,
        message: `Launcher update failed: ${err.message}`,
      });
      this.onTerminalOutput(`\r\n\x1b[31m[Launcher Updater] ${err.message}\x1b[0m\r\n`);
    });
  }

  async checkForUpdate(): Promise<LauncherUpdateInfo | null> {
    const latest = await fetchLatestReleaseByPrefix("launcher-v");
    if (!latest || !isNewerVersion(latest.version, app.getVersion())) {
      this.latestRelease = null;
      this.downloaded = false;
      this.emitInfo();
      return null;
    }

    this.latestRelease = latest;
    this.emitInfo();
    return this.getInfo();
  }

  async downloadUpdate(): Promise<void> {
    if (!this.latestRelease) {
      await this.checkForUpdate();
    }
    if (!this.latestRelease) {
      return;
    }

    if (!app.isPackaged) {
      this.onTerminalOutput(
        `\r\n\x1b[33m[Launcher Updater] Running unpackaged in dev mode; opening release page ${this.latestRelease.release.html_url}\x1b[0m\r\n`,
      );
      await shell.openExternal(this.latestRelease.release.html_url);
      return;
    }

    const feedUrl = `https://github.com/${GITHUB_REPOSITORY}/releases/download/${this.latestRelease.tag}/`;
    autoUpdater.setFeedURL({
      provider: "generic",
      url: feedUrl,
    });

    this.onProgress({
      target: "launcher",
      stage: "downloading",
      percent: 0,
      message: `Checking ${this.latestRelease.tag} installer metadata...`,
    });

    await autoUpdater.checkForUpdates();
    await autoUpdater.downloadUpdate();
  }

  quitAndInstall(): void {
    if (!app.isPackaged || !this.downloaded) {
      return;
    }
    autoUpdater.quitAndInstall(false, true);
  }

  getInfo(): LauncherUpdateInfo | null {
    if (!this.latestRelease) return null;
    return {
      version: this.latestRelease.version,
      tag: this.latestRelease.tag,
      releaseUrl: this.latestRelease.release.html_url,
      notes: this.latestRelease.release.body ?? "",
      downloaded: this.downloaded,
    };
  }

  private emitInfo(): void {
    this.onUpdateChanged(this.getInfo());
  }
}
