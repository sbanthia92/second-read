// Passes the page's API requests to the one server that runs reviews.

import { Container, getContainer } from '@cloudflare/containers';

import { refuse, gone, stillBusy } from './rules.js';

const PORT = 8080;

export class SecondRead extends Container {
  defaultPort = PORT;
  sleepAfter = '10m';

  async fetch(request) {
    // Reports live in the server's memory: if it is off, there is nothing to look up.
    if (request.method !== 'POST' && !this.ctx.container.running) return gone();
    return super.fetch(request);
  }

  // Runs after ten minutes without a request. A phone with its screen locked sends
  // none, so ask the server before switching it off. Returning waits ten more minutes.
  async onActivityExpired() {
    const server = this.ctx.container.getTcpPort(PORT);
    if (await stillBusy((url, init) => server.fetch(url, init))) return;
    await super.onActivityExpired();
  }
}

export default {
  fetch(request, env) {
    return refuse(request) ?? getContainer(env.SECOND_READ).fetch(request);
  },
};
