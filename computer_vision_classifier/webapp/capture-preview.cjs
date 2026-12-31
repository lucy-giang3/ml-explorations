const { app, BrowserWindow } = require('electron');
const http = require('node:http');
const fs = require('node:fs');
const path = require('node:path');

const assets = new Map([
  ['/', ['index.html', 'text/html']],
  ['/styles.css', ['styles.css', 'text/css']],
  ['/app.js', ['app.js', 'text/javascript']],
  ...['rock', 'paper', 'scissors'].map(name => ['/' + name + '.svg', [name + '.svg', 'image/svg+xml']]),
]);

const server = http.createServer((req, res) => {
  if (req.url === '/api/status') {
    res.writeHead(200, { 'Content-Type': 'application/json' });
    return res.end(JSON.stringify({ modelLoaded: true }));
  }
  const asset = assets.get(req.url);
  if (!asset) { res.writeHead(404); return res.end(); }
  res.writeHead(200, { 'Content-Type': asset[1] });
  res.end(fs.readFileSync(path.join(__dirname, asset[0])));
});

const pause = ms => new Promise(resolve => setTimeout(resolve, ms));
app.disableHardwareAcceleration();
app.whenReady().then(() => {
  server.listen(0, '127.0.0.1', async () => {
    try {
      const output = path.resolve(__dirname, '..', 'screenshots');
      fs.mkdirSync(output, { recursive: true });
      const window = new BrowserWindow({
        width: 1100, height: 850, show: false,
        webPreferences: { contextIsolation: true, nodeIntegration: false, sandbox: true, backgroundThrottling: false, offscreen: true },
      });
      const contents = window.webContents;
      let frame;
      contents.on('paint', (_event, _dirty, image) => { frame = image; });
      await window.loadURL('http://127.0.0.1:' + server.address().port + '/');
      await pause(800);
      fs.writeFileSync(path.join(output, 'game-ready.png'), frame.toPNG());
      await contents.executeJavaScript(`
        document.getElementById('playerScore').textContent = '1';
        document.querySelector('#playerPips i').classList.add('on');
        document.getElementById('roundLabel').textContent = 'Round 1';
        document.getElementById('predictionText').textContent = 'Rock (92%)';
        document.getElementById('cameraPlaceholder').querySelector('strong').textContent = 'Rock detected';
        document.getElementById('cameraPlaceholder').querySelector('span').textContent = 'Example prediction';
        document.getElementById('handEmpty').hidden = true;
        const hand = document.getElementById('handImage');
        hand.src = 'scissors.svg'; hand.hidden = false;
        document.getElementById('handStage').dataset.state = 'reveal';
        document.getElementById('opponentStatus').textContent = 'Played';
        document.getElementById('opponentMessage').textContent = 'Scissors';
        document.getElementById('resultTitle').textContent = 'You win this round';
        document.getElementById('resultDescription').textContent = 'Score is 1 to 0.';
        document.getElementById('playButtonText').textContent = 'Next round';
        document.getElementById('playButton').disabled = false;
      `);
      window.setSize(1101, 851);
      window.setSize(1100, 850);
      await contents.executeJavaScript('new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))');
      await pause(500);
      contents.invalidate();
      await pause(300);
      fs.writeFileSync(path.join(output, 'game-example.png'), frame.toPNG());
      window.close();
    } catch (error) { console.error(error); process.exitCode = 1; } finally {
      server.close();
      app.quit();
    }
  });
});


