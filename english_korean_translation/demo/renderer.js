const sourceText = document.getElementById('source-text');
const translateButton = document.getElementById('translate-button');
const buttonLabel = document.getElementById('button-label');
const translation = document.getElementById('translation');
const copyButton = document.getElementById('copy-button');
const statusRoot = document.getElementById('model-status');
const statusLabel = document.getElementById('status-label');
const errorMessage = document.getElementById('error-message');
const adapterHint = document.getElementById('adapter-hint');

function setError(message) {
  errorMessage.textContent = message || '';
  errorMessage.hidden = !message;
}

function updateCount() {
  document.getElementById('char-count').textContent = `${sourceText.value.length.toLocaleString()} / 8,000`;
}

function setStatus(status) {
  statusRoot.classList.toggle('ready', Boolean(status.ready));
  statusRoot.classList.toggle('error', status.state === 'error' || status.state === 'missing_adapter');
  statusLabel.textContent = status.message || status.state || 'Checking model…';
  adapterHint.textContent = status.ready
    ? `${status.model_id} · adapter loaded`
    : ['missing_adapter', 'error'].includes(status.state)
      ? status.message
      : status.state === 'loading' ? 'Loading base model and adapter…' : 'Model setup required';
  translateButton.disabled = !status.ready || !sourceText.value.trim();
  buttonLabel.textContent = status.ready ? 'Translate' : status.state === 'loading' ? 'Loading model…' : 'Model unavailable';
}

async function refreshStatus() {
  try { setStatus(await window.translator.getStatus()); }
  catch { setStatus({ state: 'starting', message: 'Starting the local translation service…' }); }
}

sourceText.addEventListener('input', () => {
  updateCount(); errorMessage.hidden = true; refreshStatus();
});

document.getElementById('clear-button').addEventListener('click', () => {
  sourceText.value = '';
  translation.textContent = 'Your translation will appear here.';
  translation.classList.add('empty'); copyButton.disabled = true;
  setError(''); updateCount(); refreshStatus(); sourceText.focus();
});

translateButton.addEventListener('click', async () => {
  const text = sourceText.value.trim();
  if (!text) return;
  translateButton.disabled = true; buttonLabel.textContent = 'Translating…';
  translation.textContent = 'Working on your translation…';
  translation.classList.add('empty'); copyButton.disabled = true; setError('');
  try {
    const result = await window.translator.translate(text);
    translation.textContent = result.translation;
    translation.classList.remove('empty'); copyButton.disabled = false;
  } catch (error) {
    translation.textContent = 'Your translation will appear here.';
    translation.classList.add('empty');
    setError(error.message || 'Translation failed. Check that the local model service is ready.');
  } finally { await refreshStatus(); }
});

copyButton.addEventListener('click', async () => {
  try {
    await navigator.clipboard.writeText(translation.textContent);
    copyButton.textContent = 'Copied';
    setTimeout(() => { copyButton.textContent = 'Copy'; }, 1200);
  } catch { setError('Could not access the clipboard. Select and copy the translation instead.'); }
});

updateCount();
refreshStatus();
setInterval(refreshStatus, 4000);
