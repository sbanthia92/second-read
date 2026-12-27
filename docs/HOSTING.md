# Hosting the web page

The page is one small server with no database and no secrets of its own. People
bring their own keys, so you pay only for the server.

## Cloudflare

Cloudflare serves the page, and [Containers](https://developers.cloudflare.com/containers/)
runs the server. The files are in `deploy/cloudflare/`.

**Set up once**

1. In the Cloudflare dashboard, turn on the Workers Paid plan ($5 a month).
2. Create an API token: start from the "Edit Cloudflare Workers" template and add
   the account permission to edit Containers. Copy your account ID too.
3. In the GitHub repository, under Settings, Secrets and variables, Actions, add
   `CLOUDFLARE_API_TOKEN` and `CLOUDFLARE_ACCOUNT_ID`.

**Put it online, or update it**

In the Actions tab, run "Put the web page online (Cloudflare)". The log ends with
the page's address. The first start can take a few minutes. An update waits up to
15 minutes for a running review, but reports still waiting on the old server are lost.

From a computer with Docker running, `npm ci && npm run deploy` in
`deploy/cloudflare/` does the same.

**Your own address.** If your domain is on Cloudflare, add this to `wrangler.jsonc`:

```jsonc
"routes": [{ "pattern": "review.example.com", "custom_domain": true }]
```

**When it is awake.** Opening the page does not start the server; a review does. It
stays on while a review runs or a report is waiting (one hour), then sleeps after
about ten quiet minutes. Cloudflare can also restart a server for its own upkeep,
which loses the reviews on it.

**Cost.** By the [October 2026 prices](https://developers.cloudflare.com/containers/pricing/),
the $5 plan covers about 6 hours awake a month at this size, and each hour after
that is about 4 cents plus processor time. So 60 hours awake is about $7 a month, and
a server that never slept would be at most about $60. Set a billing alert.

**Logs.** `wrangler.jsonc` turns off the record of each request, because the headers
hold keys. Leave it off.

## Google Cloud Run

You need a Google Cloud project with billing on, and the
[`gcloud`](https://cloud.google.com/sdk/docs/install) command, signed in. From a
clone of this repository:

```sh
gcloud run deploy second-read \
  --source . \
  --region us-central1 \
  --allow-unauthenticated \
  --max-instances 1 \
  --no-cpu-throttling \
  --concurrency 100 \
  --cpu 1 --memory 2Gi
```

It prints the page's address. Run the same command again to update it; reviews
running at that moment are lost.

Two settings matter:

- `--max-instances 1`: reviews live in memory, so every request must reach the
  same server.
- `--no-cpu-throttling`: a review keeps running after the request that started
  it. Without this, Cloud Run slows it to a stop.

**Cost.** Cloud Run bills while the server is awake, and it sleeps when nobody
uses it. The [free tier](https://cloud.google.com/run/pricing) covers about 60
hours awake a month at this size. Set a budget alert.

## Anywhere else

Any host that runs a `Dockerfile` works, with one instance, kept awake while
`GET /api/busy` says `true`, HTTPS in front and
about 2 GB of memory. The server listens on `$PORT` (8080). Do not log request
headers: the keys are in them. Turn off error trackers that capture headers.

## Check it

Set `SECONDREAD_FAKE=1` to serve placeholder reviews that need no real keys
(type any text as the key).
