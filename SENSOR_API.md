# Ground sensors API v1 for Mitti OS

Run in `~/Agri_glide_ecosystem/AGRI_GLIDE_REBUILT`. Use a private Wi-Fi network.
Generate one key per device once, save it privately, and provision that same
key on the ESP32. Reuse the saved keys across restarts.

```bash
export AGRIGLIDE_SENSOR_KEYS="$(.venv/bin/python -c 'import json,secrets; print(json.dumps({n: secrets.token_hex(32) for n in ("GROUND_01","GROUND_02")}))')"
export AGRIGLIDE_SENSOR_RETENTION_DAYS=30
.venv/bin/python -m uvicorn server.app:app --host 0.0.0.0 --port 8000
```

Use the server's Wi-Fi IPv4 address in place of `192.168.1.50`. Binding
all interfaces exposes the dashboard, ML endpoints and sensor reads too.
Limit access to trusted devices. HTTP sends keys in plaintext. Use a TLS
proxy if the network is untrusted. Reads are public to reachable clients.
Unset AGRIGLIDE_SENSOR_KEYS disables write authentication for local development.
An empty or malformed mapping fails startup. Never put keys in the frontend.

## ESP32 writer

Send one HTTP POST every 5000 ms, including when all channels are unavailable.
The device controls cadence. Every successful request creates a new row,
including retries. No backfill of device timestamps. Example wire format
for a real sample (substitute actual measurements and the provisioned key).

```http
POST /api/v1/sensors/readings HTTP/1.1
Host: 192.168.1.50:8000
Content-Type: application/json
X-Device-Key: <GROUND_01 key>

{"node_id":"GROUND_01","temperature_c":28.5,"humidity_pct":65.4,"soil_moisture_pct":42.8,"soil_raw":2450}
```

ESP32 Arduino example using HTTPClient and ArduinoJson 7. Call from loop
with a connected Wi-Fi station, provisioned key and current sample.
Populate unavailable fields as JSON null, for example `sample["soil_raw"] = nullptr;`.
HTTPClient calculates the body length.

```cpp
#include <HTTPClient.h>
#include <ArduinoJson.h>

void publishIfDue(JsonDocument& sample, const char* deviceKey) {
  static uint32_t last = 0;
  uint32_t now = millis();
  if (now - last < 5000) return;
  last = now;
  sample["node_id"] = "GROUND_01";
  String body;
  serializeJson(sample, body);
  HTTPClient http;
  http.begin("http://192.168.1.50:8000/api/v1/sensors/readings");
  http.setConnectTimeout(1500);
  http.setTimeout(2000);
  http.addHeader("Content-Type", "application/json");
  http.addHeader("X-Device-Key", deviceKey);
  int code = http.POST(body);
  http.end();
  if (code != 201) Serial.printf("Sensor POST failed (%d)\n", code);
}
```

All five keys are required. Extra keys are rejected. IDs are case-sensitive,
1–64 ASCII letters, digits, underscores or hyphens. The SIM_ prefix in any
case is reserved. Every measurement accepts null. Send finite JSON numbers
in °C (−50 to 100), humidity and calibrated moisture percentages (0–100),
and integer 12-bit ADC counts (0–4095). Send null for uncalibrated moisture.
Do not substitute zero for a missing reading.

201 returns the five submitted fields plus integer `id`, server UTC
`timestamp` (RFC 3339, microseconds, Z), and boolean `simulated`.
401 indicates missing or invalid device credentials. 422 indicates invalid
input. Errors use FastAPI's `detail` field.

## Mitti OS reads

Base URL `http://192.168.1.50:8000/api/v1/sensors`. All routes return JSON.
Poll latest and status every five seconds. Match by node_id and treat null as
unavailable. Online state describes transmissions even when measurements are null.

| GET | Response |
| --- | --- |
| /nodes | Array of node_id, last_seen (UTC), simulated for all known nodes |
| /latest?node_id=GROUND_01 | Array with latest retained reading per matching node |
| /history?node_id=GROUND_01&limit=60 | Reading array ordered by timestamp then id, newest first |
| /status?node_id=GROUND_01 | Object with timestamp, interval_seconds, simulated and nodes array |

Omit node_id to return all nodes. Empty matches yield empty arrays. History
accepts timezone-aware `since` (inclusive) and `until` (exclusive), for example
`?since=2026-12-20T10:00:00Z&until=2026-12-20T11:00:00Z&limit=720`.
Limit defaults to 100 and ranges from 1 to 1000 across the entire query.
Status entries add age_seconds and status to node metadata. Online covers
0–15 seconds, stale covers over 15 through 60 seconds, offline covers over 60.

SQLite uses WAL and a local writable file at `var/sensors.sqlite3`. Override
with AGRIGLIDE_SENSOR_DB for a persistent Pi volume. Never point it at a
simulator file. Retention is 1–3650 whole days, default 30. Reads exclude
expired records immediately. Startup and writes delete expired rows. Last-seen
metadata persists for offline nodes. SQLite can reuse deleted space.

## Isolated simulator

Run `.venv/bin/python -m scripts.sensor_simulator` in a separate terminal.
Use `http://127.0.0.1:8001/api/v1/sensors/latest` and the other GET routes.
Two SIM_ nodes emit every five seconds with simulated=true. This process
ignores live database settings, has no upload route or HTTP destination,
and deletes its temporary SQLite database on normal shutdown. Keep demo and
live sources separate in Mitti OS. Never replay sample data into the live API.
