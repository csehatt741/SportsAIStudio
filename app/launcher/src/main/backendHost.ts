import fs from "node:fs";
import net from "node:net";
import path from "node:path";
import { execFile } from "node:child_process";
import * as pty from "node-pty";
import { shell } from "electron";
import type { BackendStatus } from "@shared/ipc";
import { getAppExecutablePath, isAppVersionInstalled, readCurrentAppPointer } from "./appUpdater";
import { getDevWorkspaceRoot, isDevBackendMode, type LauncherPaths } from "./paths";

const PREFERRED_PORT = 8000;
const HEALTH_POLL_INTERVAL_MS = 500;
const STOP_GRACE_MS = 5000;

export interface BackendHostCallbacks {
  onStatusChange: (status: BackendStatus, errorMessage: string | null, appUrl: string | null) => void;
  onTerminalData: (chunk: string) => void;
}

async function findAvailablePort(preferredPort: number): Promise<number> {
  const tryPort = (port: number): Promise<number | null> =>
    new Promise((resolve) => {
      const server = net.createServer();
      server.unref();
      server.on("error", () => resolve(null));
      server.listen(port, "127.0.0.1", () => {
        const address = server.address();
        const boundPort = typeof address === "object" && address ? address.port : null;
        server.close(() => resolve(boundPort));
      });
    });

  const preferred = await tryPort(preferredPort);
  if (preferred !== null) return preferred;

  const ephemeral = await tryPort(0);
  if (ephemeral !== null) return ephemeral;

  throw new Error("Could not find an available local TCP port.");
}

function killProcessTreeWindows(pid: number): Promise<void> {
  return new Promise((resolve) => {
    execFile("taskkill", ["/PID", String(pid), "/T", "/F"], { windowsHide: true }, () => {
      resolve();
    });
  });
}

export class BackendHost {
  private ptyProcess: pty.IPty | null = null;
  private status: BackendStatus = "stopped";
  private appUrl: string | null = null;
  private stopping = false;
  private cols = 120;
  private rows = 32;

  constructor(
    private readonly paths: LauncherPaths,
    private readonly callbacks: BackendHostCallbacks,
  ) {}

  getStatus(): BackendStatus {
    return this.status;
  }

  getAppUrl(): string | null {
    return this.appUrl;
  }

  getActiveEnvFile(): string {
    if (isDevBackendMode()) {
      const backendDir = path.join(getDevWorkspaceRoot(), "app", "backend");
      const devEnv = path.join(backendDir, ".env");
      return fs.existsSync(devEnv) ? devEnv : path.join(backendDir, ".env.example");
    }
    return this.paths.appEnvFile;
  }

  resize(cols: number, rows: number): void {
    this.cols = Math.max(20, cols);
    this.rows = Math.max(5, rows);
    if (this.ptyProcess) {
      try {
        this.ptyProcess.resize(this.cols, this.rows);
      } catch {
        // Ignore resize race if process is exiting
      }
    }
  }

  writeInput(data: string): void {
    if (this.ptyProcess) {
      this.ptyProcess.write(data);
    }
  }

  async start(openBrowserOnReady = true, extraEnvOverrides?: Record<string, string>): Promise<void> {
    if (this.ptyProcess) {
      return;
    }

    this.stopping = false;
    const port = await findAvailablePort(PREFERRED_PORT);
    const url = `http://127.0.0.1:${port}`;
    this.appUrl = url;

    const launchSpec = this.resolveLaunchCommand(port);
    this.setStatus("starting", null, url);
    this.callbacks.onTerminalData(
      `\r\n\x1b[36m==> Starting SportsAI Studio backend on ${url}\x1b[0m\r\n`,
    );

    const env: Record<string, string> = {};
    for (const [k, v] of Object.entries(process.env)) {
      if (typeof v === "string") {
        env[k] = v;
      }
    }
    Object.assign(env, launchSpec.extraEnv, extraEnvOverrides);
    env.FORCE_COLOR = "1";
    env.PYTHONUTF8 = "1";
    env.TERM = "xterm-256color";

    const proc = pty.spawn(launchSpec.command, launchSpec.args, {
      name: "xterm-256color",
      cols: this.cols,
      rows: this.rows,
      cwd: launchSpec.cwd,
      env,
    });

    this.ptyProcess = proc;

    let exited = false;
    let exitCode: number | null = null;

    proc.onData((chunk) => {
      this.callbacks.onTerminalData(chunk);
    });

    proc.onExit(({ exitCode: code }) => {
      exited = true;
      exitCode = code;
      this.ptyProcess = null;

      if (this.stopping) {
        this.setStatus("stopped", null, null);
        this.callbacks.onTerminalData("\r\n\x1b[33m==> Backend stopped.\x1b[0m\r\n");
      } else {
        const message = `Backend exited unexpectedly with code ${code}.`;
        this.setStatus("error", message, null);
        this.callbacks.onTerminalData(`\r\n\x1b[31m==> ${message}\x1b[0m\r\n`);
      }
    });

    // Poll /health while process is alive (handles cold PyTorch imports and first-run model downloads)
    while (!exited && !this.stopping && this.ptyProcess === proc) {
      try {
        const response = await fetch(`${url}/health`, {
          signal: AbortSignal.timeout(1500),
        });
        if (response.ok) {
          this.setStatus("running", null, url);
          this.callbacks.onTerminalData(
            `\r\n\x1b[32m==> SportsAI Studio is ready at ${url}\x1b[0m\r\n`,
          );
          if (openBrowserOnReady) {
            await shell.openExternal(url);
          }
          return;
        }
      } catch {
        // Server not ready yet
      }

      await new Promise((r) => setTimeout(r, HEALTH_POLL_INTERVAL_MS));
    }

    if (exited && !this.stopping) {
      throw new Error(`Backend failed to start (exit code ${exitCode ?? "unknown"}).`);
    }
  }

  async stop(): Promise<void> {
    const proc = this.ptyProcess;
    if (!proc) {
      this.setStatus("stopped", null, null);
      return;
    }

    this.stopping = true;
    const pid = proc.pid;

    try {
      // Send Ctrl+C for graceful FastAPI lifespan shutdown
      proc.write("\x03");
    } catch {
      // Ignore if pipe is already closed
    }

    const deadline = Date.now() + STOP_GRACE_MS;
    while (this.ptyProcess === proc && Date.now() < deadline) {
      await new Promise((r) => setTimeout(r, 150));
    }

    if (this.ptyProcess === proc) {
      if (process.platform === "win32") {
        await killProcessTreeWindows(pid);
      } else {
        proc.kill();
      }
    }

    this.ptyProcess = null;
    this.setStatus("stopped", null, null);
  }

  private resolveLaunchCommand(port: number): {
    command: string;
    args: string[];
    cwd: string;
    extraEnv: Record<string, string>;
  } {
    if (isDevBackendMode()) {
      const repoRoot = getDevWorkspaceRoot();
      const venvPython = path.join(repoRoot, ".venv", "Scripts", "python.exe");
      const backendDir = path.join(repoRoot, "app", "backend");
      const frontendDistDir = path.join(repoRoot, "app", "frontend", "dist");
      const envFile = fs.existsSync(path.join(backendDir, ".env"))
        ? path.join(backendDir, ".env")
        : path.join(backendDir, ".env.example");

      if (!fs.existsSync(venvPython)) {
        throw new Error(`Dev mode venv Python not found at ${venvPython}. Run scripts/setup.ps1 first.`);
      }

      const extraEnv: Record<string, string> = {};
      if (!process.env.FRONTEND_DIST_PATH) {
        if (fs.existsSync(path.join(frontendDistDir, "index.html"))) {
          extraEnv.FRONTEND_DIST_PATH = frontendDistDir;
        } else {
          this.callbacks.onTerminalData(
            `\r\n\x1b[33m[Dev Mode] Built frontend not found at ${frontendDistDir}. Run "pnpm build" in app/frontend to serve the UI from FastAPI.\x1b[0m\r\n`,
          );
        }
      }

      return {
        command: venvPython,
        args: [
          "-m",
          "sportsai_app.server",
          "--host",
          "127.0.0.1",
          "--port",
          String(port),
          "--env-file",
          envFile,
        ],
        cwd: backendDir,
        extraEnv,
      };
    }

    const pointer = readCurrentAppPointer(this.paths);
    if (!pointer.version || !isAppVersionInstalled(this.paths, pointer.version)) {
      throw new Error("SportsAI Studio App is not installed yet. Click 'Check Updates' / 'Update App' to install it.");
    }

    const exePath = getAppExecutablePath(this.paths, pointer.version);
    return {
      command: exePath,
      args: [
        "--host",
        "127.0.0.1",
        "--port",
        String(port),
        "--env-file",
        this.paths.appEnvFile,
      ],
      cwd: this.paths.dataDir,
      extraEnv: {
        LOGS_PATH: this.paths.logsDir,
      },
    };
  }

  private setStatus(status: BackendStatus, errorMessage: string | null, appUrl: string | null): void {
    this.status = status;
    this.appUrl = appUrl;
    this.callbacks.onStatusChange(status, errorMessage, appUrl);
  }
}
