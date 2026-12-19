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

Hinweis: Die Classifier-Lasttests laufen standardmässig auf der CPU. Die Last schrittweise erhöhen und Queue sowie Antwortzeiten beobachten.

## Übungen

1. `baseline`: synchrone API messen
2. `batch`: Microbatching in `app/batcher.py` ergänzen
3. `stream`: SSE Token-Streaming in `app/main.py` ergänzen

Starter-Code enthält TODOs. Musterlösungen liegen in `solutions/app/`.

Ergänze `results/*.md` mit Messwerten, Screenshot-Hinweisen und kurzer Trade-off-Begründung.

## Loadtests: Classifier

Die bisherigen k6-Tests für Generierung und Streaming wurden durch drei Classifier-Modi in `k6/classify.js` ersetzt. Alle senden einzelne Kommentare an `/classify`; Microbatching übernimmt der API-Service.

```bash
docker compose up -d api prometheus grafana
# Nacheinander ausführen:
docker compose --profile load run --rm k6-classifier-single
docker compose --profile load run --rm k6-classifier-burst
docker compose --profile load run --rm k6-classifier-load
```

Jeder Test wärmt zuerst das Modell mit einer geprüften Anfrage auf. `single` sendet fünf Anfragen nacheinander mit einer Sekunde Pause: Bei unbelastetem Service sollte das Batch-Zeitfenster auslösen. `burst` sendet dreimal gleichzeitig so viele Einzelanfragen wie `MAX_BATCH_SIZE` (standardmässig acht). Damit lässt sich das Erreichen der maximalen Batch-Grösse prüfen. Parallelversand allein garantiert keinen vollen Batch: Die tatsächlichen Batchgrössen in den API-Logs und im Histogramm kontrollieren. `load` steigert über drei Minuten von einem auf zwei, vier und acht virtuelle Benutzer; CPU-Laufzeit und Queue bestimmen den tatsächlichen Durchsatz.

Erwartet werden HTTP 200 und gültige Labels/Scores; eine bestimmte Modellvorhersage wird nicht als Lasttest-Kriterium verlangt. Keine pauschale Latenzgrenze: zuerst die CPU-Baseline messen. Die Warmup-Anfrage zählt ebenfalls in den Metriken, einschliesslich k6-Zusammenfassung; für die Beurteilung der warmen Inferenz den späteren Zeitbereich auswählen. Das Histogramm der Inferenzdauer enthält beim ersten Aufruf auch das Modellladen.

Im Dashboard **Classifier Lab** den Lasttest-Zeitraum wählen, gegebenenfalls länger laufen lassen und einen Screenshot mit gefüllten Panels für die Abgabe sichern. Lasttests nicht gleichzeitig ausführen, wenn die beiden Batch-Auslöser getrennt nachgewiesen werden sollen. Die vorhandenen Batcher-Tests ergänzen diesen Funktionsnachweis.


### Durchgeführte Tests und Ergebnisse

Die drei k6-Modi wurden am 19. Dezember 2026 nacheinander gegen den lokal laufenden Compose-Stack ausgeführt. Das Dashboard zeigt den gemeinsamen Zehn-Minuten-Zeitraum mit Einzelanfragen, Burst und anschliessender steigender Last. Die folgenden Werte sind gerundete Beobachtungen aus dem Screenshot beziehungsweise der geprüften Single-Test-Zusammenfassung, keine allgemeine Leistungszusage.

![Classifier Lab: Einzelanfragen, Burst bis acht Kommentare pro Batch und steigende Last mit anschliessend geleerter Queue](docs/images/classifier-loadtests.png)

| Test | Ablauf und Zweck | Beobachtetes Ergebnis |
| --- | --- | --- |
| Single | Eine Warmup-Anfrage, danach fünf sequenzielle Anfragen; jeweils eine Sekunde Pause nach der Antwort. Prüft den Einzelanfrage-Fall des Batch-Zeitfensters. | Durchschnittliche Batch-Grösse 1. k6: 12 von 12 Checks erfolgreich, sechs HTTP-Anfragen inklusive Warmup, keine HTTP-Fehler. Mittlere HTTP-Antwortzeit ca. 2,16 s, p95 ca. 3,2 s. |
| Burst | Eine Warmup-Anfrage, danach drei Gruppen zu je acht parallelen Einzelanfragen; zwei Sekunden Pause zwischen den Gruppen. Prüft das Erreichen der maximalen Batch-Grösse. | Die durchschnittliche Batch-Grösse steigt bis 8; die Queue bleibt im gescrapten Verlauf nahe 0. k6: 50 von 50 Checks erfolgreich, 25 HTTP-Anfragen inklusive Warmup, keine HTTP-Fehler; mittlere HTTP-Antwortzeit 4,18 s, p95 4,39 s. Alle drei Burst-Iterationen abgeschlossen, keine unterbrochen. |
| Steigende Last | Nach Warmup 30 s auf 2, 60 s auf 4, 60 s auf 8 und 30 s zurück auf 0 virtuelle Benutzer. Pro Benutzer folgt die nächste Anfrage erst nach Antwort und 0,2 s Pause. | Durchsatzspitze ca. 1,1 Kommentare/s, durchschnittliche Batch-Grösse bis ca. 3, Queue-Spitze ca. 3 wartende Kommentare. Geschätzte p95-Wartezeit und p95-Batch-Inferenzdauer erreichen knapp 5 s. Nach Lastende fallen Durchsatz und Queue wieder auf 0. k6: 302 von 302 Checks erfolgreich, 151 HTTP-Anfragen inklusive Warmup, keine HTTP-Fehler; mittlere HTTP-Antwortzeit 4,22 s, p95 6,24 s. Alle 150 Last-Iterationen abgeschlossen, keine unterbrochen; Gesamtlaufzeit ca. 3 min 6 s. |

Die drei Minuten des Lastszenarios umfassen die Laststufen. Warmup und gegebenenfalls das Fertigstellen laufender Anfragen kommen hinzu. Die Single-Antwortzeiten enthalten ebenfalls den Warmup-Aufruf und sind HTTP-Gesamtzeiten, nicht reine Modell-Inferenzzeiten.

### Einordnung der Dashboard-Werte

- **Kommentare und Batches pro Sekunde:** Bei Einzelanfragen sind die Raten ähnlich. Bei Microbatching werden mehrere Kommentare mit einem Batch verarbeitet; deshalb liegt die Kommentarrate höher als die Batchrate.
- **Durchschnittliche Batch-Grösse:** Der Single-Test zeigt 1, der Burst erreicht 8. Beim gestaffelten Lasttest entstehen je nach Ankunftszeit kleinere Batches. Das ist erwartbar: Das Zeitfenster kann schon vor Erreichen des Grössenlimits ablaufen. Diese Lasttests illustrieren beide Fälle; die Scheduler-Tests prüfen die Auslösebedingungen gezielt.
- **Queue:** Gezählt werden wartende Kommentare in der Queue, ohne den gerade gesammelten oder verarbeiteten Batch. Der Rückgang auf 0 zeigt, dass der sichtbare Rückstau abgearbeitet wurde. Wegen des fünfsekündigen Scrape-Intervalls können kurze Spitzen zwischen Messpunkten fehlen.
- **Inference und Wartezeit:** Die Inferenzdauer misst die Verarbeitung eines ganzen Batches und enthält beim ersten Modellaufruf auch das Laden des Modells. Die Kommentar-Wartezeit läuft vom Einreihen bis zum Beginn der Inferenz und enthält bei Rückstau mehr als nur das 200-ms-Sammelfenster. p95-Werte werden aus Histogramm-Buckets geschätzt; sie sind keine exakten Einzelmessungen. Gleitende Zeitfenster erklären, warum Latenzkurven nach Lastende noch Werte anzeigen.
- **Labelverteilung:** Das Panel für den ausgewählten Zeitraum verwendet `increase()`. Prometheus extrapoliert auf die Zeitbereichsgrenzen, weshalb zum Beispiel 32,1 statt einer ganzen Kommentarzahl angezeigt wird. Die Verteilung zeigt Modellvorhersagen, keine geprüfte Klassifikationsqualität. Dass im Screenshot kein Kommentar als „Off-topic“ erkannt wurde, ist kein technischer Testfehler; die Lasttests verlangen gültige Antworten, nicht eine bestimmte Kategorie.

Der Screenshot dokumentiert die laufende Verarbeitung und das Abklingen der Last. Er bestätigt zusammen mit den Tests die Funktionsweise des Labs, ersetzt aber keine Bestimmung des maximalen Durchsatzes oder eine systematische Qualitätsauswertung des Modells. Die k6-Zusammenfassungen aller drei Tests sind nachfolgend als Screenshots gesichert. Alle konfigurierten Checks wurden bestanden. Dies prüft HTTP-Erfolg und die Struktur der Klassifikationsantworten, nicht die fachliche Richtigkeit jeder Kategorie.


### k6-Testnachweise

Alle HTTP-Zahlen und Antwortzeiten enthalten den jeweiligen Warmup-Aufruf. Pro Antwort werden zwei Checks ausgeführt; deshalb entspricht die Check-Anzahl dem Doppelten der HTTP-Anfragen.

| Test | HTTP-Anfragen | Erfolgreiche Checks | HTTP-Fehler | HTTP-Dauer Ø | HTTP-Dauer p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Single | 6 | 12 / 12 | 0 / 6 | 2,16 s | 3,20 s |
| Burst | 25 | 50 / 50 | 0 / 25 | 4,18 s | 4,39 s |
| Steigende Last | 151 | 302 / 302 | 0 / 151 | 4,22 s | 6,24 s |

**Single-Test:** fünf sequenzielle Testanfragen plus eine Warmup-Anfrage.

![k6 Single: 12 von 12 Checks erfolgreich, keine HTTP-Fehler](docs/images/k6-classifier-single.png)

**Burst-Test:** drei Gruppen mit je acht parallelen HTTP-Anfragen plus eine Warmup-Anfrage. Obwohl k6 nur einen virtuellen Benutzer anzeigt, versendet dieser mit `http.batch()` acht Anfragen parallel.

![k6 Burst: 50 von 50 Checks erfolgreich, keine HTTP-Fehler](docs/images/k6-classifier-burst.png)

**Steigende Last:** 150 abgeschlossene Testiterationen plus eine Warmup-Anfrage, bis zu acht virtuelle Benutzer. Keine Iterationen wurden unterbrochen.

![k6 Last: 302 von 302 Checks erfolgreich, keine HTTP-Fehler](docs/images/k6-classifier-load.png)
