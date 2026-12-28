import test from 'node:test';
import assert from 'node:assert/strict';
import { createConnectedRebuildGateway } from '../plugins/dsh-steno-plugin/package/lib/direct-rebuild-connector.mjs';

const owner = { invocation: { peer: { principal: { kind: 'owner' } } } };
const request = { sessionId: 'root', expectedSpaceId: 'custom_team-42', ownerSelection: true };
const preview = { ...request, action: 'preview' };
function fixture(options = {}) {
  const session = { id: 'root', header: {} };
  const calls = [];
  const source = { id: 'home', endpoint: 'http://127.0.0.1:8333' };
  const target = { ...source, id: request.expectedSpaceId, managed: true, client: {
    async request(job, payload, space) { calls.push(space.id); return { ok: true }; },
  } };
  const spaces = new Map([[source.id, source], [target.id, target]]);
  const gateway = createConnectedRebuildGateway({
    ctx: { sessions: new Map([[session.id, session]]) },
    registry: { route: () => source, get: id => spaces.get(id) },
    adapter: { jobFor: a => a, buildPayload: () => ({}), normalizeResponse: () => ({previewId:'selected'}) },
    env: {}, detectModelReady: () => true, ...options,
  });
  return { gateway, source, target, calls, spaces, session };
}

test('explicit owner selection resolves arbitrary managed IDs only', async () => {
  const { gateway, target, calls } = fixture();
  const result = await gateway.capability(request, owner);
  assert.equal(result.data.ownerSelection, true);
  assert.equal(result.data.boundSpaceId, target.id);
  assert.equal(result.data.canRebuild, true);
  assert.equal((await gateway.rebuild(preview, owner)).ok, true);
  assert.deepEqual(calls, [target.id]);
  const replay = await gateway.rebuild({ ...preview, action:'start', expectedSpaceId:'home', previewId:'selected', confirmRealModel:true }, owner);
  assert.equal(replay.error.code, 'CROSS_SPACE_DENIED');
});

test('non-owner cannot opt in even when local principal checks are disabled', async () => {
  const { gateway, calls } = fixture({ requireOwnerPrincipal: false });
  for (const peer of [{}, { invocation:{ peer:{ principal:{ kind:'guest' } } } }]) {
    assert.equal((await gateway.capability(request, peer)).status, 403);
    assert.equal((await gateway.rebuild(preview, peer)).status, 403);
  }
  assert.deepEqual(calls, []);
});

test('implicit, unmanaged, revoked, read-only, delegated and non-canary targets fail closed', async () => {
  const { gateway, target, calls, session } = fixture();
  assert.equal((await gateway.rebuild({ ...preview, ownerSelection:false }, owner)).status, 403);
  assert.equal((await gateway.rebuild({ ...preview, ownerSelection:'true' }, owner)).status, 400);
  for (const [key, value] of Object.entries({ managed:false, revoked:true, readOnly:true })) {
    const saved = target[key]; target[key] = value;
    assert.equal((await gateway.rebuild(preview, owner)).ok, false);
    target[key] = saved;
  }
  session.header.delegationDepth = 1;
  assert.equal((await gateway.rebuild(preview, owner)).status, 403);
  assert.deepEqual(calls, []);
  assert.equal((await fixture({ canarySpaces:['home'] }).gateway.rebuild(preview, owner)).status, 403);
});

for (const side of ['source', 'target']) {
  test(`reject ${side} replacement during health check and revocation during dispatch`, async () => {
    const f = fixture();
    f.target.check = async () => f.spaces.set(f[side].id, { ...f[side] });
    assert.equal((await f.gateway.rebuild(preview, owner)).error.code, 'SPACE_BINDING_CHANGED');
    assert.deepEqual(f.calls, []);
    const r = fixture();
    r.target.client.request = async () => { r[side].revoked = true; return { ok:true }; };
    assert.equal((await r.gateway.rebuild(preview, owner)).error.code, 'SPACE_BINDING_CHANGED');
  });
}
