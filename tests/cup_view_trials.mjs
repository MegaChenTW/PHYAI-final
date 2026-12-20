// Optional local smoke test. Run with Node 20+, FFmpeg with libx264, and Chrome.
// node tests/cup_view_trials.mjs [path-to-ffmpeg] [path-to-google-chrome]
import assert from 'node:assert/strict';
import {execFileSync, spawn} from 'node:child_process';
import {once} from 'node:events';
import {readFileSync} from 'node:fs';
import {mkdtemp, rm} from 'node:fs/promises';
import {createServer} from 'node:http';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {setTimeout as delay} from 'node:timers/promises';

const [, , ffmpeg = 'ffmpeg', chrome = 'google-chrome'] = process.argv;
const page = readFileSync(new URL('../scripts/cup_view/trials.html', import.meta.url));
const camera = readFileSync(new URL('../scripts/cup_view/index.html', import.meta.url));
function movie(seconds) {
  return execFileSync(ffmpeg, [
    '-loglevel', 'error', '-nostdin', '-f', 'lavfi', '-i', 'testsrc2=size=1280x480:rate=12',
    '-t', String(seconds), '-an', '-c:v', 'libx264', '-threads', '2', '-preset', 'ultrafast',
    '-movflags', 'frag_keyframe+empty_moov', '-f', 'mp4', 'pipe:1',
  ], {maxBuffer: 10_000_000});
}
const long = movie(5), short = movie(2);
function fixture(keys, selected, split = 'dev') {
  const models = Object.fromEntries(keys.map(key =>
    [key, {label: key.toUpperCase() + ' test', horizon: 100, weights: 'a'.repeat(64)}]));
  const trials = Array.from({length: split === 'dev' ? 32 : 100}, (_, episode) => {
    const outcomes = Object.fromEntries(keys.map(key => {
      const win = episode % 4 === (key === 'e1' ? 1 : 2);
      const inside = {e1: episode % 4 < 2, e2: true, e3: episode % 4 === 0, e4: false}[key];
      return [key, {win, inside, stage: win ? null : 'approach', seconds: key === 'e1' ? 5 : 2}];
    }));
    const blue = episode === 2 ? [9, 6.58] : [8.8, 6.38];
    return {episode, blue, pink: [9.05, 6.48], light: [3500, 4400], outcomes};
  });
  return {split, models, trials, seed: split === 'dev' ? 4107 : 95173, selected};
}

let data, requested, cameraState = 'idle';
const actions = [];
const server = createServer((req, res) => {
  if (req.method !== 'GET') actions.push([req.method, req.url]);
  res.setHeader('Cache-Control', 'no-store');
  const reply = (type, content) => res.writeHead(200, {'Content-Type': type}).end(content);
  if (req.url === '/') return reply('text/html; charset=utf-8', camera);
  if (req.url === '/metrics.json') return reply('application/json', '{}');
  if (req.url === '/status.json') return reply('application/json', JSON.stringify({
    state: cameraState, service: 'cup-view', controller: 'ACT | example', age_s: 12,
  }));
  if (req.url === '/trials') return reply('text/html; charset=utf-8', page);
  if (req.url === '/trials.json') return reply('application/json', JSON.stringify(data.final || data.dev || {}));
  const index = /^\/trials\.json\?split=(dev|final)$/.exec(req.url);
  if (index) return reply('application/json', JSON.stringify(data[index[1]] || {}));
  requested.push(req.url);
  if (!/^\/trials\/e[1-9]\/\d+\.mp4\?split=(dev|final)$/.test(req.url)) return res.writeHead(404).end();
  reply('video/mp4', req.url.startsWith('/trials/e1/') ? long : short);
});

// Use only a new temporary profile and Chrome's private pipe. No debugging port or existing tabs.
const profile = await mkdtemp(join(tmpdir(), 'cup-trials-test-'));
const browser = spawn(chrome, [
  '--headless', '--disable-gpu', '--no-first-run', '--no-default-browser-check', '--password-store=basic',
  '--disable-background-networking', '--disable-component-update', '--disable-sync', '--disable-extensions',
  '--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1', '--remote-debugging-pipe',
  '--user-data-dir=' + profile, 'about:blank',
], {stdio: ['ignore', 'ignore', 'ignore', 'pipe', 'pipe']});
const pending = new Map(), exceptions = [];
let buffer = '', nextId = 0, sessionId;
browser.stdio[4].setEncoding('utf8').on('data', chunk => {
  const messages = (buffer + chunk).split('\0');
  buffer = messages.pop();
  for (const message of messages) {
    const event = JSON.parse(message);
    if (event.method === 'Runtime.exceptionThrown') exceptions.push(event.params.exceptionDetails);
    if (event.id) {
      pending.get(event.id)(event);
      pending.delete(event.id);
    }
  }
});
function call(method, params = {}) {
  return new Promise((resolve, reject) => {
    const id = ++nextId;
    const timer = setTimeout(() => reject(Error('Timeout waiting for ' + method)), 10000);
    pending.set(id, event => {
      clearTimeout(timer);
      if (event.error) reject(Error(event.error.message));
      else resolve(event.result);
    });
    browser.stdio[3].write(JSON.stringify({id, method, params, sessionId}) + '\0');
  });
}
async function evaluate(expression) {
  const {result, exceptionDetails} = await call('Runtime.evaluate', {expression, returnByValue: true});
  assert(!exceptionDetails, exceptionDetails?.exception?.description);
  return result.value;
}
async function until(expression) {
  for (let i = 0; i < 150; i++) {
    if (await evaluate(expression)) return;
    await delay(40);
  }
  assert.fail('Timeout waiting for ' + expression);
}
async function load(catalogs, hash = '') {
  // Force a new document even when only the fragment differs.
  await call('Page.navigate', {url: 'about:blank'});
  data = catalogs;
  requested = [];
  await call('Page.navigate', {url: 'http://127.0.0.1:' + server.address().port + '/trials' + hash});
  await until("document.readyState === 'complete' && document.getElementById('reload') !== null");
  await until(data.dev || data.final ? "!$('viewer').hidden && !$('play').disabled" : "!$('reload').hidden");
}

try {
  await once(browser, 'spawn');
  server.listen(0, '127.0.0.1');
  await once(server, 'listening');
  const {targetId} = await call('Target.createTarget', {url: 'about:blank'});
  ({sessionId} = await call('Target.attachToTarget', {targetId, flatten: true}));
  await call('Runtime.enable');
  const dev = fixture(['e4', 'e2', 'e3', 'e1'], 'e3');
  const final = fixture(['e1', 'e4'], 'e1', 'final');
  await load({dev});
  assert.deepEqual(requested.sort(), ['/trials/e1/2.mp4?split=dev', '/trials/e3/2.mp4?split=dev']);
  assert(await evaluate("$('splits')?.hidden"));
  assert.match(await evaluate("$('split').textContent"), /Development split.*4107.*32 episodes/);
  assert.match(await evaluate("$('coverageA').textContent"), /Full split.*coverage.*Inside 8\/16.*Outside 0\/16/);
  assert.match(await evaluate("$('coverageB').textContent"), /Full split.*Inside 0\/8.*Outside 8\/24/);
  assert.equal(await evaluate("$('gains').textContent"), '8 gains');
  assert.equal(await evaluate("$('losses').textContent"), '8 losses');
  assert.match(await evaluate("$('poseStats').innerText"), /A · 8\/32 · 25.0%.*13.3–42.1%/);
  assert.equal(await evaluate("poseRate(10, 32)"), '10/32 · 31.2% [18.0–48.6%]');
  assert.equal(await evaluate("poseRate(14, 32)"), '14/32 · 43.8% [28.2–60.7%]');
  assert.equal(await evaluate("document.querySelector('#blue [aria-current=true]').value"), '15');
  assert.equal(await evaluate("document.querySelector('#pink [aria-current=true]').value"), '9');
  await evaluate("$('play').click()");
  await until("[...document.querySelectorAll('video')].every(v => !v.paused && v.currentTime > .1)");
  await evaluate("$('play').click(); $('seek').value = 3; $('seek').dispatchEvent(new Event('input'))");
  await until("[...document.querySelectorAll('video')].every(v => v.paused && !v.seeking)");
  assert.deepEqual(await evaluate("[...document.querySelectorAll('video')].map(v => v.currentTime)"), [3, 2]);
  await evaluate("$('restart').click()");
  await until("[...document.querySelectorAll('video')].every(v => !v.paused && v.currentTime < 1)");
  await evaluate("document.querySelector('#blue [aria-current=true]').click()");
  assert.equal(await evaluate("$('count').textContent"), '1 of 32 shown');
  const oneStart = await evaluate("$('poseStats').innerText");
  assert.match(oneStart, /B · 1\/1 · 100.0%.*20.7–100.0%/);
  assert.match(await evaluate("$('coverageB').textContent"), /Inside 0\/8.*Outside 8\/24/);
  assert.equal(requested.length, 2);
  await evaluate("$('filter').value = 'Loss'; $('filter').dispatchEvent(new Event('change'))");
  assert.equal(await evaluate("document.querySelectorAll('video').length"), 0);
  assert.equal(await evaluate("$('poseStats').innerText"), oneStart);
  await evaluate("$('reset').click(); $('next').click()");
  await until("!$('play').disabled && $('episode').value === '3'");
  await evaluate("$('b').value = 'e1'; $('b').dispatchEvent(new Event('change'))");
  assert.equal(await evaluate("$('a').value"), 'e3');
  assert.match(await evaluate("$('coverageA').textContent"), /Inside 0\/8.*Outside 8\/24/);
  assert.match(await evaluate("$('coverageB').textContent"), /Inside 8\/16.*Outside 0\/16/);
  await evaluate("$('b').value = 'e2'; $('b').dispatchEvent(new Event('change'))");
  assert.match(await evaluate("$('coverageB').textContent"), /Inside 8\/32.*Outside N\/A/);
  const pose = value => evaluate("$('pose').value = '" + value + "'; $('pose').dispatchEvent(new Event('change'))");
  await pose('bOnly');
  assert.equal(await evaluate("$('count').textContent"), '24 of 32 shown');
  assert.match(await evaluate("$('poseStats').innerText"), /B · 8\/24 · 33.3%/);
  await pose('neither');
  assert.equal(await evaluate("$('count').textContent"), '0 of 32 shown');
  assert.match(await evaluate("$('poseStats').innerText"), /A · N\/A/);
  await evaluate("$('reset').click()");
  assert(await evaluate("$('pose').value === 'all' && $('reset').disabled"));
  await call('Emulation.setDeviceMetricsOverride', {width: 360, height: 800, deviceScaleFactor: 1, mobile: true});
  assert(await evaluate('document.documentElement.scrollWidth <= 360'));
  await load({final});
  assert.deepEqual(requested.sort(), ['/trials/e1/2.mp4?split=final', '/trials/e4/2.mp4?split=final']);
  assert(await evaluate("$('splits').hidden"));
  await load({dev, final});
  assert.deepEqual(requested.sort(), ['/trials/e1/2.mp4?split=final', '/trials/e4/2.mp4?split=final']);
  assert(await evaluate("!$('splits').hidden && document.documentElement.scrollWidth <= 360"));
  assert(await evaluate("document.querySelector('.film').getBoundingClientRect().bottom <= innerHeight"));
  assert.match(await evaluate("$('split').textContent"), /Final split.*95173.*100 episodes/);
  assert.match(await evaluate("$('coverageB').textContent"), /Inside N\/A.*Outside 25\/100/);
  assert.equal(await evaluate("$('splits').querySelector('[aria-current=page]').hash"), '#final');
  await evaluate("document.querySelector('#blue [aria-current=true]').click()");
  await evaluate("$('filter').value = 'Gain'; $('filter').dispatchEvent(new Event('change'))");
  assert.equal(await evaluate("$('count').textContent"), '1 of 100 shown');
  await pose('outsideA');
  assert.match(await evaluate("$('poseStats').innerText"), /B · 1\/1/);
  await evaluate("window.oldVideos = [...document.querySelectorAll('video')]; $('play').click()");
  await until("oldVideos.every(v => !v.paused)");
  requested = [];
  await evaluate("document.querySelector('a[href=\"#dev\"]').click()");
  await until("location.hash === '#dev' && $('count').textContent === '32 of 32 shown' && !$('play').disabled");
  assert.deepEqual(requested.sort(), ['/trials/e1/2.mp4?split=dev', '/trials/e3/2.mp4?split=dev']);
  assert(await evaluate("oldVideos.every(v => v.paused && !v.hasAttribute('src') && !v.isConnected)"));
  assert(await evaluate("$('reset').disabled && $('filter').value === 'all' && $('pose').value === 'all' && $('a').length === 4"));
  assert.equal(await evaluate("$('splits').querySelector('[aria-current=page]').hash"), '#dev');
  assert.equal(await evaluate("document.querySelectorAll('.cells button').length"), 32);
  assert.match(await evaluate("$('coverageA').textContent"), /Inside 8\/16.*Outside 0\/16/);
  await evaluate('history.back()');
  await until("$('count').textContent === '100 of 100 shown' && !$('play').disabled");
  assert(await evaluate("$('a').length === 2 && $('b').value === 'e4' && $('filter').length === 8"));
  await load({dev, final}, '#dev');
  assert.deepEqual(requested.sort(), ['/trials/e1/2.mp4?split=dev', '/trials/e3/2.mp4?split=dev']);
  assert.equal(await evaluate("$('episodeLink').hash"), '#dev/e1/e3/2');
  const exact = '#final/e4/e1/5?pose=bOnly&filter=Gain&blue=0&pink=9';
  await load({dev, final}, exact);
  assert.deepEqual(requested.sort(), ['/trials/e1/5.mp4?split=final', '/trials/e4/5.mp4?split=final']);
  assert.equal(await evaluate("$('episodeLink').hash"), exact);
  assert.equal(await evaluate("$('episode').value"), '5');
  assert.equal(await evaluate("$('count').textContent"), '25 of 100 shown');
  assert.match(await evaluate("$('poseStats').innerText"), /B · 25\/50/);
  assert(await evaluate("document.documentElement.scrollWidth <= 360"));
  await evaluate("$('next').click()");
  await until("!$('play').disabled && $('episode').value === '9'");
  assert.equal(await evaluate("location.hash"), exact.replace('/5?', '/9?'));
  await evaluate("location.hash = '#final/e1/e4/30'");
  await until("$('episode').value === '30' && !$('play').disabled && $('reset').disabled");
  assert.equal(await evaluate("$('a').value"), 'e1');
  for (const invalid of ['#dev/e1/e9/1', '#dev/e1/e1/3', '#dev/e1/e3/32', '#dev/e1/e3/0/extra']) {
    await load({dev, final}, invalid);
    assert.deepEqual(requested.sort(), ['/trials/e1/2.mp4?split=dev', '/trials/e3/2.mp4?split=dev']);
    assert.equal(await evaluate('location.hash'), '#dev');
  }
  await load({dev: fixture(['e1'], null), final}, '#final');
  await evaluate("document.querySelector('a[href=\"#dev\"]').click()");
  await until("$('second').hidden && $('filter').length === 3 && !$('play').disabled");
  assert.equal(await evaluate("document.querySelectorAll('video').length"), 1);
  assert(await evaluate("$('episodeLink').hidden && !$('episodeLink').hasAttribute('href')"));
  assert.equal(await evaluate("$('pose').length"), 3);
  assert(!/B ·/.test(await evaluate("$('poseStats').innerText")));
  await evaluate("document.querySelector('a[href=\"#final\"]').click()");
  await until("!$('second').hidden && $('filter').length === 8 && !$('play').disabled");
  assert.equal(await evaluate("document.querySelectorAll('video').length"), 2);
  assert(await evaluate("!$('a').disabled && !$('b').disabled && $('count').textContent === '100 of 100 shown'"));
  await load({dev, final: dev}, '#final');
  assert(await evaluate("$('splits').hidden && $('count').textContent === '32 of 32 shown'"));
  await load({dev: fixture(['e1'], null)}, '#final');
  assert.deepEqual(requested, ['/trials/e1/1.mp4?split=dev']);
  assert(await evaluate("$('splits').hidden && $('second').hidden && $('change').hidden"));
  await load({});
  assert.deepEqual(requested, []);
  await call('Page.navigate', {url: 'http://127.0.0.1:' + server.address().port + '/'});
  await until("document.querySelector('#status')?.textContent === 'Idle' && !launch.hidden");
  assert(await evaluate("message.hidden && document.documentElement.scrollWidth <= 360"));
  const lab = 'cd ~/PHYAI-final && python3 -m scripts.cup_pipeline.watch ';
  assert.equal(await evaluate('command.textContent'), lab + 'scripted');
  await evaluate("preview.value = 'act'; preview.dispatchEvent(new Event('change'))");
  assert.equal(await evaluate('command.textContent'), lab + 'act');
  await evaluate("preview.value = 'act --policy e8'; terminal.value = 'win'; terminal.dispatchEvent(new Event('change'))");
  const ssh = 'ssh.exe -t lab-6000 "' + lab + 'act --policy e8"';
  assert.equal(await evaluate('command.textContent'), ssh);
  // Stub clipboard access to avoid changing the host clipboard.
  await evaluate("Object.defineProperty(navigator, 'clipboard', {value: {writeText: async t => {window.copied = t}}}); copy.click()");
  await until("copy.textContent === 'Copied'");
  assert.equal(await evaluate('window.copied'), ssh);
  await evaluate("navigator.clipboard.writeText = () => {throw Error()}; copy.click()");
  assert.equal(await evaluate("window.getSelection().toString()"), ssh);
  assert(await evaluate("document.documentElement.scrollWidth <= 360"));
  cameraState = 'waiting';
  await until("launch.hidden && !message.hidden");
  cameraState = 'idle';
  await until("!launch.hidden && message.hidden");
  assert.equal(await evaluate('command.textContent'), ssh);
  assert.deepEqual(actions, []);
  assert.deepEqual(requested, []);
  assert.deepEqual(exceptions, []);
  console.log('ACT trial viewer and read-only live preview tests passed.');
} finally {
  if (browser.pid && browser.exitCode === null && browser.signalCode === null) {
    browser.kill();
    await once(browser, 'exit');
  }
  server.closeAllConnections();
  server.close();
  // Chrome helper processes may finish writing the profile just after exit.
  await rm(profile, {recursive: true, force: true, maxRetries: 5});
}
