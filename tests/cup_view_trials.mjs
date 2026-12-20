// Optional local smoke test. Run with Node 20+, FFmpeg with libx264, and Chrome.
// node tests/cup_view_trials.mjs [path-to-ffmpeg] [path-to-google-chrome]
import assert from 'node:assert/strict';
import {execFileSync, spawn} from 'node:child_process';
import {once} from 'node:events';
import {mkdtempSync, readFileSync, rmSync} from 'node:fs';
import {createServer} from 'node:http';
import {resolve} from 'node:path';
import {setTimeout as delay} from 'node:timers/promises';

const [, , ffmpeg = 'ffmpeg', chrome = 'google-chrome'] = process.argv;
const page = readFileSync(new URL('../scripts/cup_view/trials.html', import.meta.url));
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
      return [key, {win, inside: win, stage: win ? null : 'approach', seconds: key === 'e1' ? 5 : 2}];
    }));
    const blue = episode === 2 ? [9, 6.58] : [8.8, 6.38];
    return {episode, blue, pink: [9.05, 6.48], light: [3500, 4400], outcomes};
  });
  return {split, models, trials, seed: 42, selected};
}

let data, requested;
const server = createServer((req, res) => {
  res.setHeader('Cache-Control', 'no-store');
  const reply = (type, content) => res.writeHead(200, {'Content-Type': type}).end(content);
  if (req.url === '/trials') return reply('text/html; charset=utf-8', page);
  if (req.url === '/trials.json') return reply('application/json', JSON.stringify(data));
  requested.push(req.url);
  if (!/^\/trials\/e[1-9]\/\d+\.mp4\?split=(dev|final)$/.test(req.url)) return res.writeHead(404).end();
  reply('video/mp4', req.url.startsWith('/trials/e1/') ? long : short);
});

// Use only a new temporary profile and Chrome's private pipe. No debugging port or existing tabs.
const profile = mkdtempSync(resolve('.cup-trials-test-'));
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
async function load(fixture) {
  data = fixture;
  requested = [];
  await call('Page.navigate', {url: 'http://127.0.0.1:' + server.address().port + '/trials'});
  await until("document.readyState === 'complete' && document.getElementById('reload') !== null");
  await until(data.trials ? "!$('viewer').hidden && !$('play').disabled" : "!$('reload').hidden");
}

try {
  await once(browser, 'spawn');
  server.listen(0, '127.0.0.1');
  await once(server, 'listening');
  const {targetId} = await call('Target.createTarget', {url: 'about:blank'});
  ({sessionId} = await call('Target.attachToTarget', {targetId, flatten: true}));
  await call('Runtime.enable');
  await load(fixture(['e4', 'e2', 'e3', 'e1'], 'e3'));
  assert.deepEqual(requested.sort(), ['/trials/e1/2.mp4?split=dev', '/trials/e3/2.mp4?split=dev']);
  assert.equal(await evaluate("$('gains').textContent"), '8 gains');
  assert.equal(await evaluate("$('losses').textContent"), '8 losses');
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
  assert.equal(requested.length, 2);
  await evaluate("$('filter').value = 'Loss'; $('filter').dispatchEvent(new Event('change'))");
  assert.equal(await evaluate("document.querySelectorAll('video').length"), 0);
  await evaluate("$('reset').click(); $('next').click()");
  await until("!$('play').disabled && $('episode').value === '3'");
  await evaluate("$('b').value = 'e1'; $('b').dispatchEvent(new Event('change'))");
  assert.equal(await evaluate("$('a').value"), 'e3');
  await call('Emulation.setDeviceMetricsOverride', {width: 360, height: 800, deviceScaleFactor: 1, mobile: true});
  assert(await evaluate('document.documentElement.scrollWidth <= 360'));
  await load(fixture(['e1', 'e4'], 'e1', 'final'));
  assert.deepEqual(requested.sort(), ['/trials/e1/2.mp4?split=final', '/trials/e4/2.mp4?split=final']);
  await load(fixture(['e1'], null));
  assert.deepEqual(requested, ['/trials/e1/1.mp4?split=dev']);
  await load({});
  assert.deepEqual(requested, []);
  assert.deepEqual(exceptions, []);
  console.log('ACT trial viewer smoke test passed.');
} finally {
  if (browser.pid && browser.exitCode === null && browser.signalCode === null) {
    browser.kill();
    await once(browser, 'exit');
  }
  server.closeAllConnections();
  server.close();
  rmSync(profile, {recursive: true, force: true, maxRetries: 4});
}
