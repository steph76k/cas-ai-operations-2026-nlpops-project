# ai-operations-nlp-batch-stream

## Configuration

Local settings are stored in `.env`. For a fresh checkout, create it from the
versioned template before starting the services:

```bash
cp .env.example .env
```

Docker Compose reads `.env` and passes the settings referenced in
`docker-compose.yml` to the containers. The Compose defaults also work without
this file. `.env` is ignored by Git; `.env.example` contains the shared defaults.
Edit `.env` to change the model, CPU settings, batch settings or local Grafana
login. Batch settings apply to classification and the original generation batcher.

After changing `.env`, recreate the affected services to apply the values:

```bash
docker compose up -d api grafana
```

## Project: Step 1 - English comment classification

`POST /classify` uses the Hugging Face zero-shot classification pipeline with
`facebook/bart-large-mnli`. Each comment receives one of these labels:

- `Constructive criticism`
- `Agreement or support`
- `Sarcasm or irony`
- `Off-topic`
- `Anger or rant`
- `Conspiracy claims`

Start Docker Desktop, then build and start the API:

```bash
docker build -t batch-stream-base ./base
docker compose up --build api
```

In another terminal, send the first English example (no local Python dependencies needed):

```bash
curl --fail-with-body http://localhost:8000/classify \
  -H 'Content-Type: application/json' \
  -d '{"comment":"The article should include the actual costs and compare alternative solutions."}'
```

The response contains `comment`, `label` and `score`. The expected label for this
example is `Constructive criticism`, but the actual model prediction must be
checked. The score measures the model's relative preference among the six labels;
it is not a guarantee of correctness.

Alternatively, run the Python client inside the container:

```bash
docker compose exec api python scripts/client_classify.py
```

The first classification downloads and loads the model; allow several minutes
and sufficient memory. Later requests reuse the loaded model and cached files.
Classification uses microbatching and exports Prometheus metrics as described
below. The original generation endpoints remain
available and use their separate `MODEL_ID` setting.

English examples and expected labels are in `scripts/classification_examples.json`.
They are initial evaluation examples, not verified model results. The assumed
article topic is transport policy. The endpoint currently receives only the
comment, so it cannot reliably determine whether a comment is off-topic relative
to a specific article. `Conspiracy claims` describes a type of claim, not a
fact-checking result.

Use single quotes around comments containing `!` in Bash:

```bash
docker compose exec api python scripts/client_classify.py --comment 'This is outrageous! I am sick of these useless politicians!'
```

## Project: Step 2 - Classification microbatching

Each `POST /classify` request enters a bounded queue and awaits its own result.
The worker starts a collection window when it takes the first queued comment.
It processes the collected comments when either `BATCH_WINDOW_MS` expires
(default 200 ms) or `MAX_BATCH_SIZE` is reached (default 8).
The deadline is fixed and is not extended by new comments. While inference is
running, further requests wait in the queue; the window is not a bound on total
request latency.

The classifier receives the comments as a list in one pipeline call, with an
explicit inference `batch_size`. Each HTTP caller receives the result for its
own comment. A full queue returns HTTP 503. A failed batch reports errors to its
waiting requests, and the worker continues with subsequent batches.

Recreate the API after changing batch settings or code:

```bash
docker compose up -d --build api
docker compose logs -f api
```

In a second terminal, send three concurrent comments to exercise the window
trigger, then eight to exercise the size trigger:

```bash
docker compose exec api python scripts/client_classify_batch.py --n 3
docker compose exec api python scripts/client_classify_batch.py --n 8
```

Look for `Classification microbatch: size=3` or `size=8` in the API logs.
Actual batch composition depends on request arrival times; these commands are
manual smoke tests. A single sequential client cannot fill a batch because it
waits for each response before sending another request. The first model load
can still take several minutes. Batching is not guaranteed to be faster on CPU.

Deterministic scheduler tests use a fake classifier without downloading a model:

```bash
python3 -m unittest discover -s tests -v
```

## Project: Step 3 - Prometheus metrics

`GET /metrics` exports these classification metrics in Prometheus text format:

| Metric | Type | Meaning |
| --- | --- | --- |
| `comments_classified_total` | Counter | Successfully classified comments |
| `batches_processed_total` | Counter | Successfully processed microbatches |
| `batch_size` | Histogram | Number of comments per attempted microbatch |
| `batch_inference_duration_seconds` | Histogram | Pipeline duration per attempted microbatch; includes model loading on the first call |
| `batch_wait_time_seconds` | Histogram | Time per comment from enqueueing until inference starts, including queue backlog and collection time |
| `microbatch_queue_size` | Gauge | Comments currently queued; excludes the batch being collected or processed |
| `comments_classified_by_label_total{label="..."}` | Counter | Successfully classified comments per predicted category |

Histograms export `_bucket`, `_sum`, and `_count` series. Failed inference attempts
are included in batch size and timing histograms, but do not increment successful
comment or batch counters. Metrics reset when the API process restarts.

Start the API and Prometheus, generate requests, then inspect the metrics:

```bash
docker compose up -d api prometheus
docker compose exec api python scripts/client_classify_batch.py --n 8
curl http://localhost:8000/metrics
```

Prometheus scrapes `api:8000/metrics` every five seconds. At
<http://localhost:9090/targets>, the `api` target should be `UP`. Query examples:

```promql
rate(comments_classified_total[1m])
rate(batch_size_sum[1m]) / rate(batch_size_count[1m])
histogram_quantile(0.95, sum by (le) (rate(batch_inference_duration_seconds_bucket[5m])))
microbatch_queue_size
sum by (label) (rate(comments_classified_by_label_total[5m]))
```

Allow several scrapes and send repeated requests to see useful rates.
The **Classifier Lab** Grafana dashboard is provisioned automatically in the
**Inference Lab** folder from `grafana/dashboards/classifier_lab.json`.
Start Grafana with `docker compose up -d grafana` and open
<http://localhost:3000/d/classifier-lab>. It shows classification throughput,
queue depth, average and p95 microbatch size, p95 inference and wait times,
and predicted labels. Inference duration includes the initial model load;
it does not measure end-to-end HTTP latency.

Metric tests additionally require `prometheus-client` from `base/requirements.txt`;
without it, local test discovery skips those tests.

Lokales Übungslab für vier Lektionen zu Batch Inference, Token-Streaming

## Build Base Image

```bash
cd base
docker build . -t batch-stream-base
```

## Start

```bash
docker compose up --build api prometheus grafana
```

- API: <http://localhost:8000/docs>
- Prometheus: <http://localhost:9090>
- Grafana: <http://localhost:3000> (admin / admin)

## Python Script Tests

See: https://docs.python.org/3/library/venv.html

### venv erstellen:
```bash
python -m venv .venv
```

### venv aktivieren (Windows):
```bash
.\.venv\Scripts\activate
```

### venv aktivieren (Mac / Linux):
```bash
source venv/bin/activate
```

### Install dependency (httpx):
```bash
pip install httpx
```

### Run test:
```bash
python scripts/client_sync.py --n 20
```

## Lokales Modell

Die API nutzt jetzt ein echtes lokales Hugging-Face/Transformers-Modell.

Default in `docker-compose.yml`:

```yaml
MODEL_ID: "HuggingFaceTB/SmolLM2-135M-Instruct"
MODEL_DEVICE: "cpu"
```

Beim ersten Start wird das Modell heruntergeladen und im Docker-Volume `hf-cache` gespeichert. Für sehr schwache Laptops kann testweise ein noch kleineres Modell gesetzt werden:

```bash
MODEL_ID=sshleifer/tiny-gpt2 docker compose up --build api prometheus grafana
```

Hinweis: Mit CPU sind k6-Lasttests deutlich langsamer. Für Unterrichtsmessungen daher `max_tokens` in den k6-Skripten klein halten oder die VUs reduzieren.

## Übungen

1. `baseline`: synchrone API messen
2. `batch`: Microbatching in `app/batcher.py` ergänzen
3. `stream`: SSE Token-Streaming in `app/main.py` ergänzen

Starter-Code enthält TODOs. Musterlösungen liegen in `solutions/app/`.

Ergänze `results/*.md` mit Messwerten, Screenshot-Hinweisen und kurzer Trade-off-Begründung.

## Loadtests

```bash
docker compose --profile load run --rm k6-sync
docker compose --profile load run --rm k6-batch
docker compose --profile load run --rm k6-stream
```
