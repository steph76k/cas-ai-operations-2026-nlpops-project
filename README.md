# NLP Operations – Kommentar-Klassifikation mit Microbatching

Projektarbeit im CAS AI Operations an der FHNW. Eine FastAPI-Anwendung klassifiziert englischsprachige Kommentare mit einem lokalen Hugging-Face-Modell. Microbatching ermöglicht die gemeinsame Verarbeitung paralleler Anfragen. Prometheus, Grafana und k6 dienen zur Messung und Analyse des Verhaltens unter Last.

## 1. Installation und Start

Voraussetzung: Docker mit Docker Compose.

```bash
cp .env.example .env
docker build -t batch-stream-base ./base
docker compose up -d --build --wait api prometheus grafana
```

| Dienst | URL |
| --- | --- |
| FastAPI / Swagger UI | <http://localhost:8000/docs> |
| Prometheus | <http://localhost:9090> |
| Grafana – Classifier Lab | <http://localhost:3000/d/classifier-lab> |

Die Grafana-Standardanmeldung lautet `admin / admin`. Die Konfiguration erfolgt über `.env` (Vorlage: `.env.example`).

Der Startbefehl wartet auf den API-Healthcheck, bevor Testanfragen gesendet werden.
Der Healthcheck bestätigt die HTTP-Bereitschaft; das Modell wird beim ersten
Klassifikationsaufruf geladen.

## 2. Kommentar-Klassifikation

Für die Klassifikation werden bewusst englischsprachige Kommentare und Kategorien verwendet, da das gewählte Modell in ersten Tests mit englischen Texten bessere Ergebnisse lieferte als mit deutschen.

Der Endpunkt `POST /classify` verwendet das Zero-Shot-Modell `facebook/bart-large-mnli`. Jeder Kommentar wird einer von sechs Kategorien zugeordnet:

- `Constructive criticism`
- `Agreement or support`
- `Sarcasm or irony`
- `Off-topic`
- `Anger or rant`
- `Conspiracy claims`

### Beispielanfrage

```bash
curl --fail-with-body http://localhost:8000/classify \
  -H 'Content-Type: application/json' \
  -d '{"comment":"The article should include the actual costs and compare alternative solutions."}'
```

Die Antwort enthält `comment`, `label` und `score`. Erwartet wird hier `Constructive criticism`.

Beim ersten Aufruf wird das Modell heruntergeladen und geladen. Weitere Aufrufe verwenden das bereits geladene Modell. Die Beispieldaten und erwarteten Kategorien befinden sich in `scripts/classification_examples.json`.

Der Score beschreibt die relative Präferenz des Modells für eine Kategorie, nicht die nachgewiesene Klassifikationsqualität. Ohne Artikelkontext ist insbesondere die Erkennung von `Off-topic` eingeschränkt. `Conspiracy claims` ist eine Kategorie, keine Faktenprüfung.

## 3. Microbatching

Anfragen werden in einer begrenzten Queue gesammelt und gemeinsam an das Modell übergeben. Ein Batch wird verarbeitet, sobald eine der beiden Bedingungen erfüllt ist:

| Parameter | Standardwert | Funktion |
| --- | ---: | --- |
| `BATCH_WINDOW_MS` | 200 ms | Maximales Sammelfenster ab dem ersten Kommentar im Batch |
| `MAX_BATCH_SIZE` | 8 | Maximale Anzahl Kommentare pro Batch |

Jede Anfrage erhält ihr eigenes Klassifikationsergebnis. Bei voller Queue antwortet die API mit HTTP 503. Nach einem fehlgeschlagenen Batch verarbeitet der Worker weitere Anfragen.

Das Sammelfenster begrenzt nicht die gesamte Wartezeit: Während der Inferenz können sich weitere Anfragen in der Queue ansammeln.

### Funktionstests

```bash
docker compose exec api python scripts/client_classify_batch.py --n 3
docker compose exec api python scripts/client_classify_batch.py --n 8
docker compose logs -f api
python3 -m unittest discover -s tests -v
```

Die parallelen Anfragen dienen zur Prüfung der beiden Batch-Auslöser. Die Unit-Tests prüfen den Scheduler mit einem simulierten Klassifikator ohne Modell-Download. Für die lokalen Metriktests wird zusätzlich `prometheus-client` benötigt.

## 4. Monitoring

Prometheus erfasst alle fünf Sekunden die Metriken unter `GET /metrics`. Das Grafana-Dashboard **Classifier Lab** wird automatisch bereitgestellt.

| Prometheus-Metrik | Typ | Beschreibung |
| --- | --- | --- |
| `comments_classified_total` | Counter | Erfolgreich klassifizierte Kommentare |
| `batches_processed_total` | Counter | Erfolgreich verarbeitete Batches |
| `batch_size` | Histogram | Anzahl Kommentare pro Batch |
| `batch_inference_duration_seconds` | Histogram | Inferenzdauer pro Batch |
| `batch_wait_time_seconds` | Histogram | Wartezeit pro Kommentar bis zum Inferenzbeginn |
| `microbatch_queue_size` | Gauge | Anzahl wartender Kommentare in der Queue |
| `comments_classified_by_label_total` | Counter | Erfolgreiche Klassifikationen pro Kategorie |

Die Histogramme erfassen auch fehlgeschlagene Inferenzversuche. Die Inferenzdauer enthält beim ersten Aufruf die Modellladezeit. Die Queue-Metrik enthält weder den gerade gesammelten noch den laufenden Batch.

## 5. Lasttests mit k6

Die drei Tests werden nacheinander ausgeführt. Jeder beginnt mit einer Warmup-Anfrage.

```bash
docker compose --profile load run --rm k6-classifier-single
docker compose --profile load run --rm k6-classifier-burst
docker compose --profile load run --rm k6-classifier-load
```

| Test | Szenario |
| --- | --- |
| Single | 5 sequenzielle Anfragen mit 1 s Pause nach der Antwort |
| Burst | 3 Gruppen mit je 8 parallelen Anfragen und 2 s Pause zwischen den Gruppen |
| Steigende Last | 3 Minuten mit bis zu 8 virtuellen Benutzern (2, 4, 8, 0); je Benutzer 0,2 s Pause nach der Antwort |

### Ergebnisse

Die Tests wurden lokal mit CPU-Inferenz durchgeführt.

| Test | HTTP-Anfragen | Erfolgreiche Checks | HTTP-Fehler | HTTP-Dauer Ø | HTTP-Dauer p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Single | 6 | 12 / 12 | 0 | 2,16 s | 3,20 s |
| Burst | 25 | 50 / 50 | 0 | 4,18 s | 4,39 s |
| Steigende Last | 151 | 302 / 302 | 0 | 4,22 s | 6,24 s |

Alle Werte der Tabelle enthalten den jeweiligen Warmup-Aufruf. Die Checks prüfen den HTTP-Erfolg und die Antwortstruktur, nicht die fachliche Richtigkeit der Klassifikation.

### Grafana-Dashboard

![Classifier Lab – Single, Burst und steigende Last](docs/images/classifier-loadtests.png)

- **Single:** durchschnittliche Batch-Grösse von 1.
- **Burst:** durchschnittliche Batch-Grösse erreicht 8.
- **Steigende Last:** Durchsatzspitze von ca. 1,1 Kommentaren/s, durchschnittliche Batch-Grösse bis ca. 3 und Queue-Spitze von ca. 3 Kommentaren. Nach Lastende wird die Queue vollständig abgebaut.

Bei steigender Last erreichen die geschätzte p95-Wartezeit und p95-Batch-Inferenzdauer knapp 5 s. Die Werte stammen aus dem Dashboard (Histogramm-Schätzungen, fünfsekündiges Scrape-Intervall) und sind von den HTTP-Gesamtzeiten zu unterscheiden.

### k6-Testnachweise

**Single**

![k6 Single – 12 von 12 Checks erfolgreich](docs/images/k6-classifier-single.png)

**Burst**

![k6 Burst – 50 von 50 Checks erfolgreich](docs/images/k6-classifier-burst.png)

**Steigende Last**

![k6 Last – 302 von 302 Checks erfolgreich](docs/images/k6-classifier-load.png)

## 6. Fazit

Alle drei Lasttests wurden ohne HTTP-Fehler abgeschlossen. Microbatching funktioniert sowohl bei Einzelanfragen über das Sammelfenster als auch bei parallelen Anfragen über die maximale Batch-Grösse. Prometheus und Grafana machen Durchsatz, Batch-Grösse, Wartezeit und Queue-Auslastung sichtbar.

Ein grösserer Batch bedeutet nicht automatisch einen höheren Durchsatz bei CPU-Inferenz. Für eine quantitative Bewertung des Performancegewinns wäre ein vergleichbarer Lasttest ohne Microbatching erforderlich. Die Klassifikationsqualität und der maximale Durchsatz wurden nicht systematisch evaluiert.
