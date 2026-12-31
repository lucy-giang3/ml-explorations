const { contextBridge, ipcRenderer } = require('electron');

contextBridge.exposeInMainWorld('translator', {
  getStatus: () => ipcRenderer.invoke('translator:status'),
  translate: (text) => ipcRenderer.invoke('translator:translate', text),
});
