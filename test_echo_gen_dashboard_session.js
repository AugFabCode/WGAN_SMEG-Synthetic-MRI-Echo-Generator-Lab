// Dependency-free Node regression tests for the browser's real inlined JS session helpers.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const html = fs.readFileSync(path.join(__dirname, 'echo_gen_dashboard.html'), 'utf8');
const inline = html.match(/<script>([\s\S]*?)<\/script>/);
assert.ok(inline, 'Dashboard inline script exists');
const begin = inline[1].indexOf('async function dashboardApiError(response)');
const end = inline[1].indexOf('function charts()', begin);
assert.ok(begin >= 0 && end > begin, 'Session helpers are present');
const helpers = inline[1].slice(begin, end);

const response = (status, data) => ({
  status, ok: status >= 200 && status < 300,
  async json() { return data; },
  clone() { return response(status, data); },
});

const activeToken = 'n'.repeat(43);
const oldToken = 'o'.repeat(43);
function context(fetchImpl) {
  const elements = {'session-notice': {textContent: ''}};
  const sandbox = {fetch: fetchImpl, token: oldToken, sessionRefreshPromise: null,
    $: key => elements[key], console, Error};
  vm.createContext(sandbox);
  vm.runInContext(helpers, sandbox);
  return {sandbox, elements};
}

async function main() {
  // A stale-token 403 is guaranteed not to reach Jobs.start on the server.
  // Refresh only this case; resend the EXACT body, exactly once.
  const calls = [];
  const {sandbox: s, elements} = context(async (url, opts) => {
    calls.push({url, opts});
    if (url === '/api/session') return response(200, {token: activeToken});
    assert.equal(url, '/api/start');
    return opts.headers['X-Echo-Token'] === activeToken
      ? response(200, {state: 'running'}) : response(403, {code: 'session_expired'});
  });
  const body = JSON.stringify({
    action: 'prepare',
    config: {CHUNK_GRID: [6, 6, 4], MIN_BRAIN_FRACTION_PER_CHUNK: 0.50,
      OVERWRITE_PREPROCESSING: true, OVERWRITE_DERIVED: true},
  });
  const result = await s.postWithSession('/api/start',
    {method: 'POST', headers: {'Content-Type': 'application/json'}, body});
  assert.equal(result.status, 200);
  assert.deepEqual(calls.map(x => x.url), ['/api/start', '/api/session', '/api/start']);
  assert.equal(calls[0].opts.body, body);
  assert.equal(calls[2].opts.body, body);
  assert.equal(calls[0].opts.headers['X-Echo-Token'], oldToken);
  assert.equal(calls[2].opts.headers['X-Echo-Token'], activeToken);
  assert.match(elements['session-notice'].textContent, /settings were preserved/);

  // Invalid Host is a separate error and MUST NOT result in reconnect or replay.
  const badHostCalls = [];
  const {sandbox: h} = context(async (url, opts) => {
    badHostCalls.push(url);
    return response(403, {code: 'invalid_host'});
  });
  const badHostResult = await h.postWithSession('/api/start', {method: 'POST', body});
  assert.equal(badHostResult.status, 403);
  assert.deepEqual(badHostCalls, ['/api/start']);
  assert.match((await h.dashboardApiError(badHostResult)).message, /Host/);

  // A second expiry does not recurse. Exactly two POSTs, one refresh request.
  const repeatedCalls = [];
  const {sandbox: e} = context(async (url, opts) => {
    repeatedCalls.push(url);
    if(url === '/api/session') return response(200, {token: activeToken});
    return response(403, {code: 'session_expired'});
  });
  const secondExpiry = await e.postWithSession('/api/start', {method: 'POST', body});
  assert.equal(secondExpiry.status, 403);
  assert.deepEqual(repeatedCalls, ['/api/start', '/api/session', '/api/start']);

  // If renewal is unavailable, the original action is NOT replayed and the
  // populated form remains intact in the running document.
  const unavailableCalls = [];
  const {sandbox: u} = context(async (url, opts) => {
    unavailableCalls.push(url);
    return url === '/api/session'
      ? response(403, {code: 'invalid_host'})
      : response(403, {code: 'session_expired'});
  });
  await assert.rejects(u.postWithSession('/api/start', {method: 'POST', body}),
    /Could not renew dashboard session/);
  assert.deepEqual(unavailableCalls, ['/api/start', '/api/session']);

  // The stop button uses the same expiry-recovery path, without a body.
  const stopCalls = [];
  const {sandbox: t} = context(async (url, opts) => {
    stopCalls.push({url, token: opts?.headers?.['X-Echo-Token']});
    if (url === '/api/session') return response(200, {token: activeToken});
    return opts.headers['X-Echo-Token'] === activeToken
      ? response(200, {state: 'stopping'}) : response(403, {code: 'session_expired'});
  });
  const stopped = await t.postWithSession('/api/stop', {method: 'POST'});
  assert.equal(stopped.status, 200);
  assert.deepEqual(stopCalls.map(x=>x.url), ['/api/stop', '/api/session', '/api/stop']);

  console.log('Dashboard browser session reconnection regression tests passed');
}
main().catch(e => {console.error(e); process.exitCode = 1;});
