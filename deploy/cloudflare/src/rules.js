// What reaches the server, and when it may sleep. Kept free of Cloudflare
// imports so that plain Node can test it.

const answer = (error, status) =>
  Response.json({ error }, { status, headers: { 'Cache-Control': 'no-store' } });

export const gone = () => answer('This review is no longer here. Start it again.', 404);

// A response for requests that should not wake the server, else null.
export function refuse(request) {
  if (new URL(request.url).pathname !== '/api/review') return answer('Not found.', 404);
  if (request.method === 'POST') {
    return request.headers.get('X-Anthropic-Key') ? null : answer('Add your Anthropic key first.', 400);
  }
  if (request.method === 'GET' || request.method === 'DELETE') {
    return request.headers.get('X-Review-Id') ? null : gone();
  }
  return answer('Not allowed.', 405);
}

// True while a review runs or a finished report is waiting to be read. A server that
// does not answer counts as idle, so a broken one is switched off and stops costing.
export async function stillBusy(fetchFromServer) {
  try {
    const res = await fetchFromServer('http://server/api/busy', { signal: AbortSignal.timeout(20_000) });
    return (await res.json()).busy === true;
  } catch {
    return false;
  }
}
