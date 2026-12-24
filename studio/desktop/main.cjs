/**
 * The Studio as a Windows application. It starts the same server as `wl studio` and shows it in a
 * window of its own. Training runs in separate processes, so closing the window does not end it.
 *
 * engine.json, beside the program, says which Python has WorldLearner and where the Runs are:
 *     {"python": "path/to/python.exe", "runs": "path/to/runs", "worlds": "path/to/worlds"}
 * Paths are relative to that file. Without "worlds", they are made beside the folder of Runs.
 */

const { spawn } = require("node:child_process");
const { existsSync, mkdirSync, readFileSync } = require("node:fs");
const path = require("node:path");
const { app, BrowserWindow, dialog, session, shell } = require("electron");

const BAR = { color: "#181516", symbolColor: "#a39a98", height: 30 };
let server = null;
let window = null;

function engine() {
  const beside = path.dirname(app.isPackaged ? process.execPath : __dirname);
  const file = process.env.WORLDLEARNER_ENGINE ?? path.join(beside, "engine.json");
  if (!existsSync(file)) throw new Error(`${file} is missing. It says where Python and the Runs are.`);
  const { python, runs, worlds = path.join(runs, "..") } = JSON.parse(readFileSync(file, "utf8"));
  const from = (place) => path.resolve(path.dirname(file), place);
  if (!existsSync(from(python))) throw new Error(`There is no Python at ${from(python)}, which ${file} names.`);
  mkdirSync(from(worlds), { recursive: true });
  return { python: from(python), runs: from(runs), worlds: from(worlds) };
}

/** Start the server and return its address, which carries the session token. */
function start() {
  const { python, runs, worlds } = engine();
  server = spawn(python, ["-m", "worldlearner", "studio", "--no-browser", `--root=${runs}`], {
    cwd: worlds,
    windowsHide: true,
    stdio: ["ignore", "pipe", "pipe"],
  });
  return new Promise((found, failed) => {
    let said = "";
    let trouble = "";
    server.stderr.on("data", (text) => (trouble = (trouble + text).slice(-2000)));
    server.stdout.on("data", (text) => {
      said += text;
      if (said.includes("\n")) found(said.split("\n")[0].trim());
    });
    server.once("error", failed);
    server.once("exit", () => {
      server = null;
      failed(new Error(trouble || "The server stopped without a word."));
    });
  });
}

async function open() {
  const address = await start();
  const { origin } = new URL(address);
  // The page is ours, but give it no more than it needs.
  session.defaultSession.setPermissionRequestHandler((_, permission, answer) =>
    answer(permission === "clipboard-sanitized-write"),
  );
  window = new BrowserWindow({
    width: 1480,
    height: 900,
    minWidth: 900,
    minHeight: 560,
    show: false,
    title: "WorldLearner Studio",
    backgroundColor: "#110f10",
    titleBarStyle: "hidden",
    titleBarOverlay: BAR,
    webPreferences: { contextIsolation: true, sandbox: true, nodeIntegration: false },
  });
  window.removeMenu();
  window.once("ready-to-show", () => window.show());
  window.on("closed", () => (window = null));
  window.webContents.setWindowOpenHandler(({ url }) => {
    if (url.startsWith("https://")) void shell.openExternal(url);
    return { action: "deny" };
  });
  window.webContents.on("will-navigate", (event, url) => {
    if (new URL(url).origin !== origin) event.preventDefault();
  });
  await window.loadURL(address);
}

if (!app.requestSingleInstanceLock()) {
  app.quit();
} else {
  app.on("second-instance", () => {
    if (window?.isMinimized()) window.restore();
    window?.focus();
  });
  app.on("window-all-closed", () => app.quit());
  app.on("quit", () => server?.kill());
  app.whenReady().then(open).catch((error) => {
    dialog.showErrorBox("WorldLearner Studio could not start", error.message);
    app.quit();
  });
}
