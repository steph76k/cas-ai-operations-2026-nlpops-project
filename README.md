# ai-operations-nlp-batch-stream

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
This step classifies requests individually. Microbatching and classification
metrics will be added in the next steps. The original generation endpoints remain
available and use their separate `MODEL_ID` setting.

English examples and expected labels are in `scripts/classification_examples.json`.
They are initial evaluation examples, not verified model results. The assumed
article topic is transport policy. The endpoint currently receives only the
comment, so it cannot reliably determine whether a comment is off-topic relative
to a specific article. `Conspiracy claims` describes a type of claim, not a
fact-checking result.

### First manual evaluation

The six English examples were submitted to the running `/classify` endpoint.
Observed results with the current label wording and hypothesis template:

| Expected label | Predicted label | Score |
| --- | --- | --- |
| Constructive criticism | Constructive criticism | 0.362 |
| Agreement or support | Agreement or support | 0.913 |
| Sarcasm or irony | Agreement or support | 0.466 |
| Off-topic | Sarcasm or irony | 0.477 |
| Anger or rant | Anger or rant | 0.461 |
| Conspiracy claims | Conspiracy claims | 0.597 |

Four of six examples matched the expected labels. This small smoke test confirms
working inference, not general classification accuracy. Sarcasm was missed, and
off-topic classification lacks article context. More descriptive label wording
is a proposed improvement and has not yet been applied or evaluated.

Use single quotes around comments containing `!` in Bash:

```bash
docker compose exec api python scripts/client_classify.py --comment 'This is outrageous! I am sick of these useless politicians!'
```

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
