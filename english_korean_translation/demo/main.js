const { app, BrowserWindow, ipcMain } = require('electron');
const path = require('node:path');
const fs = require('node:fs');
const http = require('node:http');
const { spawn } = require('node:child_process');

const APP_ROOT = __dirname;
const BACKEND_URL = 'http://127.0.0.1:8765';
let mainWindow;
let backendProcess;

function readSettings() {
  const settings = JSON.parse(fs.readFileSync(path.join(APP_ROOT, 'settings.json'), 'utf8'));
  const adapterPath = path.isAbsolute(settings.adapter_dir)
    ? settings.adapter_dir
    : path.resolve(APP_ROOT, settings.adapter_dir);
  return { ...settings, adapterPath };
}

function startBackend() {
  const settings = readSettings();
  const venvPython = path.join(APP_ROOT, '.venv', 'Scripts', 'python.exe');
  const python = process.env.PYTHON_EXECUTABLE || process.env.PYTHON ||
    (fs.existsSync(venvPython) ? venvPython : 'python');
  backendProcess = spawn(python, [path.join(APP_ROOT, 'backend', 'server.py')], {
    cwd: APP_ROOT,
    env: {
      ...process.env,
      PYTHONUNBUFFERED: '1',
      QWEN_MODEL_ID: settings.model_id,
      QWEN_ADAPTER_DIR: settings.adapterPath,
      QWEN_MAX_NEW_TOKENS: String(settings.max_new_tokens || 256),
    },
    windowsHide: true,
    stdio: ['ignore', 'pipe', 'pipe'],
  });
  backendProcess.stdout.on('data', (chunk) => console.log(`[translator] ${chunk}`));
  backendProcess.stderr.on('data', (chunk) => console.error(`[translator] ${chunk}`));
  backendProcess.on('error', (error) => console.error('Could not start Python backend:', error));
  backendProcess.on('exit', (code, signal) => {
    console.log(`Python backend exited (code=${code}, signal=${signal})`);
    backendProcess = undefined;
  });
}

function trusted(event) {
  return Boolean(mainWindow && event.sender === mainWindow.webContents &&
    event.senderFrame?.url.startsWith('file://'));
}

function backendRequest(endpoint, options = {}) {
  return new Promise((resolve, reject) => {
    const requestUrl = new URL(`${BACKEND_URL}${endpoint}`);
    const body = options.body || '';
    const headers = { ...(options.headers || {}) };
    if (body && !headers['Content-Length']) {
      headers['Content-Length'] = String(Buffer.byteLength(body));
    }

    const request = http.request(requestUrl, {
      method: options.method || 'GET',
      headers,
    }, (response) => {
      const chunks = [];
      response.on('data', (chunk) => chunks.push(chunk));
      response.on('error', reject);
      response.on('end', () => {
        let result;
        try {
          result = JSON.parse(Buffer.concat(chunks).toString('utf8'));
        } catch {
          reject(new Error('The local translation service returned an invalid response.'));
          return;
        }
        if ((response.statusCode || 500) >= 400) {
          reject(new Error(result.detail || `Backend returned ${response.statusCode}`));
          return;
        }
        resolve(result);
      });
    });

    // Node's http client has no response-header deadline by default. Model
    // generation can take several minutes on CPU, so do not impose one here.
    request.setTimeout(0);
    request.on('error', reject);
    if (body) request.write(body);
    request.end();
  });
}

ipcMain.handle('translator:status', async (event) => {
  if (!trusted(event)) throw new Error('Untrusted renderer');
  try {
    return await backendRequest('/api/status');
  } catch {
    return { state: 'starting', ready: false, message: 'Starting the local translation service…' };
  }
});

ipcMain.handle('translator:translate', async (event, text) => {
  if (!trusted(event)) throw new Error('Untrusted renderer');
  if (typeof text !== 'string' || text.trim().length === 0) {
    throw new Error('Enter English text to translate.');
  }
  return backendRequest('/api/translate', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ text }),
  });
});

function createWindow() {
  mainWindow = new BrowserWindow({
    width: 1100,
    height: 780,
    minWidth: 760,
    minHeight: 620,
    backgroundColor: '#10131d',
    title: 'Translation Model',
    webPreferences: {
      preload: path.join(APP_ROOT, 'preload.js'),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
    },
  });
  mainWindow.webContents.setWindowOpenHandler(() => ({ action: 'deny' }));
  mainWindow.loadFile(path.join(APP_ROOT, 'index.html'));
  mainWindow.on('closed', () => { mainWindow = undefined; });
}

app.whenReady().then(() => {
  startBackend();
  createWindow();
  app.on('activate', () => {
    if (BrowserWindow.getAllWindows().length === 0) createWindow();
  });
});

app.on('before-quit', () => {
  if (backendProcess && !backendProcess.killed) backendProcess.kill();
});
app.on('window-all-closed', () => {
  if (process.platform !== 'darwin') app.quit();
});

