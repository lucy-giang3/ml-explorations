const { contextBridge } = require('electron');
contextBridge.exposeInMainWorld('translator', {
  getStatus: async () => ({ state: 'ready', ready: true, model_id: 'Qwen/Qwen3-4B', message: 'Model ready' }),
  translate: async () => ({ translation: '비가 그친 뒤, 우리는 강가를 따라 걸으며 물에 비친 도시의 불빛을 바라보았습니다.' }),
});
