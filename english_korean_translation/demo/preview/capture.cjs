const { app, BrowserWindow } = require('electron');
const path = require('node:path');
const fs = require('node:fs');

app.whenReady().then(async () => {
  const root = path.resolve(__dirname, '..');
  const output = path.resolve(root, '..', 'screenshots');
  fs.mkdirSync(output, { recursive: true });
  const window = new BrowserWindow({
    width: 1100, height: 780,
    webPreferences: { preload: path.join(__dirname, 'preload.cjs'), contextIsolation: true, nodeIntegration: false, sandbox: true, backgroundThrottling: false },
  });
  const contents = window.webContents;
  await window.loadFile(path.join(root, 'index.html'));
  await contents.executeJavaScript(`
    document.getElementById('source-text').value = 'After the rain stopped, we walked along the river and watched the city lights reflect on the water.';
    document.getElementById('source-text').dispatchEvent(new Event('input'));
  `);
  await new Promise(resolve => setTimeout(resolve, 800));
  fs.writeFileSync(path.join(output, 'translator-ready.png'), (await contents.capturePage()).toPNG());
  await contents.executeJavaScript("document.getElementById('translate-button').click()", true);
  const result = await contents.executeJavaScript(`
    new Promise(resolve => {
      const check = () => {
        const text = document.getElementById('translation').textContent;
        if (text.includes('비가 그친 뒤')) resolve(text);
        else setTimeout(check, 100);
      };
      check();
    })
  `);
  if (!result.includes('비가 그친 뒤')) throw new Error('Preview translation did not appear');
  await new Promise(resolve => setTimeout(resolve, 500));
  window.setSize(1101, 781);
  window.setSize(1100, 780);
  await contents.executeJavaScript("new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))");
  await contents.capturePage();
  await new Promise(resolve => setTimeout(resolve, 500));
  fs.writeFileSync(path.join(output, 'translator-example.png'), (await contents.capturePage()).toPNG());
  window.close();
  app.quit();
}).catch(error => { console.error(error); app.exit(1); });


