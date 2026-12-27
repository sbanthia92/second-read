import assert from 'node:assert/strict';
import { test } from 'node:test';

import { refuse, stillBusy } from '../src/rules.js';

const ask = (method, headers = {}, path = '/api/review') =>
  refuse(new Request(`https://example.com${path}`, { method, headers }));

test('real requests reach the server', () => {
  assert.equal(ask('POST', { 'X-Anthropic-Key': 'k' }), null);
  assert.equal(ask('GET', { 'X-Review-Id': 'r' }), null);
  assert.equal(ask('DELETE', { 'X-Review-Id': 'r' }), null);
});

test('other requests are answered without waking it', async () => {
  assert.equal(ask('POST').status, 400);
  assert.equal(ask('GET').status, 404);
  assert.equal(ask('PUT').status, 405);
  assert.equal(ask('GET', {}, '/api/busy').status, 404);
  assert.match((await ask('POST').json()).error, /Anthropic key/);
});

test('the server stays on only while it says it is busy', async () => {
  assert.equal(await stillBusy(async () => Response.json({ busy: true })), true);
  assert.equal(await stillBusy(async () => Response.json({ busy: false })), false);
  assert.equal(await stillBusy(async () => new Response('broken', { status: 500 })), false);
  assert.equal(await stillBusy(async () => { throw new Error('down'); }), false);
});
