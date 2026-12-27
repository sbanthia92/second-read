# Hosting the web page

The page is one small server with no database and no secrets of its own. People
bring their own keys, so you pay only for the server.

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

Any host that runs a `Dockerfile` works, with one instance, HTTPS in front and
about 2 GB of memory. The server listens on `$PORT` (8080). Do not log request
headers: the keys are in them. Turn off error trackers that capture headers.

## Check it

Set `SECONDREAD_FAKE=1` to serve placeholder reviews that need no real keys
(type any text as the key).
