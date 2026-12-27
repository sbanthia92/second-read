// The page: collect a draft and keys, start a review, follow it, show the report.

const $ = (id) => document.getElementById(id);
const API = '/api/review';
const KINDS = ['text', 'file', 'url'];
const POLL_MS = 2000;

let markdown = '';
let watching = ''; // id of the review on screen, so an old poll cannot overwrite a new one

// Storage throws in some private modes. The page then works without remembering.
const memory = {
  get(name) { try { return localStorage.getItem(name) ?? ''; } catch { return ''; } },
  set(name, value) {
    try {
      if (value) localStorage.setItem(name, value);
      else localStorage.removeItem(name);
    } catch { /* not remembered */ }
  },
};

function show(view) {
  for (const id of ['start', 'running', 'done']) $(id).hidden = id !== view;
  scrollTo(0, 0);
  if (view !== 'start') $(view).querySelector('h1').focus({ preventScroll: true });
}

function fail(message) {
  show('start');
  $('error').textContent = message;
  $('error').scrollIntoView({ block: 'center' });
}

/* ---------- Draft ---------- */

const tabs = KINDS.map((kind) => $(`tab-${kind}`));
const kindNow = () => KINDS[tabs.findIndex((t) => t.getAttribute('aria-selected') === 'true')];

function pick(kind) {
  KINDS.forEach((k, i) => {
    tabs[i].setAttribute('aria-selected', String(k === kind));
    tabs[i].tabIndex = k === kind ? 0 : -1;
    $(`panel-${k}`).hidden = k !== kind;
  });
}
tabs.forEach((tab, i) => {
  tab.addEventListener('click', () => pick(KINDS[i]));
  tab.addEventListener('keydown', (e) => {
    const step = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
    if (!step) return;
    const next = (i + step + KINDS.length) % KINDS.length;
    pick(KINDS[next]);
    tabs[next].focus();
  });
});

$('text').addEventListener('input', () => {
  const count = ($('text').value.match(/\S+/g) ?? []).length;
  $('words').textContent = count
    ? `${count.toLocaleString()} ${count === 1 ? 'word' : 'words'}. The limit is 20,000.`
    : 'Up to 20,000 words.';
});

/* ---------- Keys ---------- */

const KEYS = ['anthropic', 'tavily'];

function labelKeys() {
  const saved = Boolean(memory.get('key.anthropic'));
  $('keys-title').textContent = saved ? 'Your keys (saved in this browser)' : 'Your keys';
  return saved;
}
for (const name of KEYS) $(name).value = memory.get(`key.${name}`);
$('keys').open = !labelKeys();

$('forget-keys').addEventListener('click', () => {
  for (const name of KEYS) {
    $(name).value = '';
    memory.set(`key.${name}`, '');
  }
  labelKeys();
});

/* ---------- Review ---------- */

async function call(method, { id, headers = {}, body } = {}) {
  if (id) headers['X-Review-Id'] = id;
  const res = await fetch(API, { method, headers, body });
  const data = res.status === 204 ? {} : await res.json().catch(() => ({}));
  return { status: res.status, ok: res.ok, data };
}

$('start').addEventListener('submit', async (e) => {
  e.preventDefault();
  $('error').textContent = '';
  const kind = kindNow();
  const form = new FormData();
  const value = kind === 'file' ? $('file').files[0] : $(kind).value.trim();
  if (!value) {
    const ask = { text: 'Paste your draft first.', file: 'Choose a file first.', url: 'Add a link first.' };
    return fail(ask[kind]);
  }
  if (kind === 'file' && value.size > 9_900_000) return fail('That file is too large. The limit is 10 MB.');
  form.set(kind, kind === 'url' && !/^https?:\/\//i.test(value) ? `https://${value}` : value);
  form.set('profile', $('profile').value);
  form.set('focus', $('focus').value.trim());

  const keys = Object.fromEntries(KEYS.map((name) => [name, $(name).value.trim()]));
  if (!keys.anthropic) {
    $('keys').open = true;
    return fail('Add your Anthropic key first.');
  }
  if (!Object.values(keys).every((k) => /^[\x21-\x7e]*$/.test(k))) {
    return fail('One of the keys does not look right. Copy it again.');
  }
  const button = e.submitter ?? $('start').querySelector('[type=submit]');
  button.disabled = true;
  try {
    const headers = { 'X-Anthropic-Key': keys.anthropic };
    if (keys.tavily) headers['X-Tavily-Key'] = keys.tavily;
    const { ok, data } = await call('POST', { headers, body: form });
    if (!ok) return fail(data.error ?? 'The review could not start. Try again.');
    for (const name of KEYS) memory.set(`key.${name}`, $('remember').checked ? keys[name] : '');
    if (labelKeys()) $('keys').open = false;
    memory.set('review', data.id);
    watch(data.id);
  } catch {
    fail('No connection. Check your internet and try again.');
  } finally {
    button.disabled = false;
  }
});

function progress(percent, message) {
  const bar = document.querySelector('.progress');
  bar.setAttribute('aria-valuenow', percent);
  bar.firstElementChild.style.transform = `scaleX(${percent / 100})`;
  if ($('step').textContent !== message) $('step').textContent = message;
}

async function watch(id) {
  watching = id;
  progress(0, 'Starting');
  show('running');
  while (watching === id) {
    let answer = null;
    try {
      answer = await call('GET', { id });
    } catch {
      $('step').textContent = 'No connection. Trying again.';
    }
    if (watching !== id) return;
    if (answer?.status === 404) return finish(() => fail(answer.data.error));
    if (answer?.ok) {
      const { state, percent, message, error, html } = answer.data;
      if (state === 'failed') return finish(() => fail(error));
      if (state === 'done') {
        markdown = answer.data.markdown;
        $('report').innerHTML = html; // escaped on the server; the page's CSP blocks scripts
        watching = '';
        return show('done');
      }
      progress(percent, message);
    }
    await new Promise((resolve) => { setTimeout(resolve, POLL_MS); });
  }
}

// Leave the current review: nothing to come back to after a reload.
function finish(then) {
  watching = '';
  memory.set('review', '');
  then();
}

function drop() {
  const id = memory.get('review') || watching;
  if (id) call('DELETE', { id }).catch(() => {});
  finish(() => show('start'));
}
$('stop').addEventListener('click', drop);
$('again').addEventListener('click', () => {
  drop();
  $('report').replaceChildren();
  markdown = '';
});

/* ---------- Report ---------- */

function flash(button, message) {
  const label = button.dataset.label ??= button.textContent;
  button.textContent = message;
  setTimeout(() => { button.textContent = label; }, 1500);
}
// A summary line opens the section that holds its full finding, then goes to it.
$('report').addEventListener('click', (e) => {
  const link = e.target.closest('.summary a');
  if (!link) return;
  e.preventDefault();
  const target = $(link.hash.slice(1));
  target.closest('details').open = true;
  target.scrollIntoView({ block: 'start' });
  (target.tagName === 'DETAILS' ? target.firstElementChild : target).focus({ preventScroll: true });
});

$('share').hidden = !navigator.share;
$('share').addEventListener('click', () => {
  navigator.share({ title: 'Second Read report', text: markdown }).catch(() => {});
});
$('copy').addEventListener('click', async () => {
  try {
    await navigator.clipboard.writeText(markdown);
    flash($('copy'), 'Copied');
  } catch {
    flash($('copy'), 'Not allowed');
  }
});
$('save').addEventListener('click', () => {
  const link = document.createElement('a');
  link.href = URL.createObjectURL(new Blob([markdown], { type: 'text/markdown' }));
  link.download = 'second-read-report.md';
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 10_000);
});

// A review started before a reload or a locked screen is still on the server.
const unfinished = memory.get('review');
if (unfinished) watch(unfinished);
