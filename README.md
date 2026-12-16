# Vavetek Autonomous 3D Navigation Agent

## 1. Project Title and Overview

The Vavetek Autonomous 3D Navigation Agent plans routes through a bounded
three-dimensional scene. A user supplies a scene and a natural-language request;
the application interprets the request, proposes route candidates, validates
them against scene constraints, ranks valid routes, and writes a JSON result.

The LLM is used to interpret intent and select from a small set of application
tools. Route geometry, candidate generation, validation, and ranking remain
deterministic application operations. The LLM does not create route
coordinates or decide whether a route is valid.

## 2. Key Features

- Natural-language requests with supported constraint updates.
- Provider-neutral LLM contracts and synchronous OpenAI-compatible and Ollama
  clients.
- Deterministic direct, corridor, altitude, and multi-bend route proposals.
- Validation of endpoints, waypoint count, workspace bounds, altitude, obstacle
  clearance, and maximum route distance.
- Shortest-distance or obstacle-clearance ranking with deterministic
  tie-breaking.
- Incremental planning with a maximum of 12 completed planning attempts.
- Immutable result models, JSON serialization, and validation against the
  supplied result schema.
- Optional, versioned session persistence for effective constraints.
- Append-only JSONL event logging.
- Offline unit and CLI integration tests; provider tests use mocked HTTP
  transports.

## 3. Architecture and Design

The project separates domain rules, application orchestration, and
infrastructure adapters:

- **`domain/`** defines immutable scene geometry, route candidates, and
  validation and selection result models.
- **`application/`** defines provider-neutral contracts and coordinates the
  agent, tools, incremental planning, result construction, and attempt limits.
- **`infrastructure/`** implements scene parsing, geometry, route generation,
  validation, selection, LLM providers, serialization, persistence, and
  telemetry.
- **`datasets/`** contains the supplied example scenes.
- **`schema/`** contains the result JSON Schema used by the CLI.
- **`tests/`** contains unit tests and offline CLI/session/logging integration
  tests.

High-level execution flow:

```mermaid
flowchart LR
    CLI[CLI] --> Parser[Scene Parser]
    Parser --> BaseScene[Validated base scene]
    BaseScene --> Store[Optional Session Store]
    Store --> EffectiveScene[Effective scene and constraints]
    BaseScene --> EffectiveScene
    EffectiveScene --> Agent[Navigation Agent]
    CLI --> Agent
    Agent <--> Provider[LLM Provider]
    Agent --> Executor[Navigation Tool Executor]
    Executor --> PlanningSession[Incremental Planning Session]
    PlanningSession --> PlanningService[Route Planning Service]
    PlanningService --> Generator[Route Generator]
    Generator --> Validator[Route Validator]
    Validator --> PlanningSession
    PlanningSession --> Selector[Route Selector]
    Selector --> NavResult[Navigation Result]
    NavResult --> Executor
    Executor --> Builder[Result Builder]
    Builder --> FinalResult[Final Navigation Result]
    Agent --> FinalResult
    FinalResult --> CLI
    CLI --> Serializer[Result Serializer and Schema Validator]
    Serializer --> Output[JSON Output]
    CLI -. optional load and save .-> Store
    CLI --> Events[Event Sink]
    Agent --> Events
    Executor --> Events
    Events --> JSONL[JSONL Event Log]
```

`RoutePlanningService` calls the generator once and validates every candidate
in that batch. The planning session owns accumulated evidence and attempt
accounting. On finish, it invokes the selector once; the tool executor passes
the resulting navigation evidence to the result builder. The CLI serializes
and writes the final result.

## 4. Important Design Decisions

- **Deterministic navigation:** the generator proposes candidates from the
  scene and prior candidates. The validator and selector operate on explicit
  scene and route data, independently of LLM output.
- **Restricted LLM responsibilities:** the LLM can interpret intent, request
  one planning batch at a time, inspect a summary, and ask to finish. The
  allow-listed tools perform the underlying application operations.
- **Attempt accounting:** one attempt is one generator call followed by
  validation of its returned batch. A completed empty batch counts; a failed
  generation/validation operation does not. A planning request can complete
  at most 12 attempts.
- **No unsupported infeasibility claims:** an empty batch means only that the
  generator returned no candidates in that batch. It is not proof that no
  route exists.
- **Route distinctness:** candidate routes are sampled at intervals no longer
  than 0.02 m. A pair is distinct when at least one sample on either route is
  at least 1.5 m from every sample on the other route.
- **Ranking:** `shortest` ranks by length, then greater clearance;
  `clearance` ranks by clearance, then shorter length. Primary values within
  0.001 m are treated as tied in groups anchored to the best remaining value.
  Remaining ties use fewer waypoints, lexicographic waypoint coordinates, and
  candidate ID as the final fallback. If clearance is undefined because there
  are no obstacles, clearance preference falls back to shorter length.
- **Evidence-based results:** three routes produce `ok`; one or two routes need
  a supported shortfall to produce `partial`; zero routes after 12 attempts
  produce `not_found`. In the current agent workflow, partial results arise
  after the 12-attempt budget is exhausted. `infeasible` requires explicit proof
  evidence and is never inferred from an empty batch or exhausted budget.
  Errors are represented separately from route outcomes.

## 5. Project Structure

```text
.
├── application/
│   ├── interfaces/
│   │   ├── event_sink.py
│   │   ├── geometry_service.py
│   │   ├── llm_client.py
│   │   ├── route_generator.py
│   │   ├── route_selector.py
│   │   ├── route_validator.py
│   │   └── tool_executor.py
│   ├── incremental_planning.py
│   ├── llm_contracts.py
│   ├── navigation_agent.py
│   ├── navigation_orchestrator.py
│   ├── navigation_tool_executor.py
│   ├── planning_limits.py
│   ├── result_builder.py
│   ├── result_models.py
│   └── route_planning_service.py
├── datasets/
│   ├── case_a.json
│   ├── case_b.json
│   └── case_c.json
├── domain/
│   ├── exceptions.py
│   └── models/
│       ├── bounds.py
│       ├── obstacle.py
│       ├── point.py
│       ├── route_candidate.py
│       ├── route_selection_result.py
│       ├── route_validation_result.py
│       └── scene.py
├── infrastructure/
│   ├── geometry/euclidean_geometry.py
│   ├── llm/
│   │   ├── configuration.py
│   │   ├── errors.py
│   │   ├── http_transport.py
│   │   ├── json_conversion.py
│   │   ├── ollama_client.py
│   │   ├── openai_compatible_client.py
│   │   ├── provider_factory.py
│   │   └── response_utils.py
│   ├── parsers/scene_parser.py
│   ├── route_generation/geometric_route_generator.py
│   ├── selection/geometric_route_selector.py
│   ├── serialization/
│   │   ├── result_schema_validator.py
│   │   └── result_serializer.py
│   ├── session_store.py
│   ├── storage/atomic_file.py
│   ├── telemetry/jsonl_event_logger.py
│   └── validation/geometric_route_validator.py
├── schema/result.schema.json
├── tests/
│   ├── integration/test_run_cli.py
│   └── unit/
├── .env.example
├── README.md
├── requirements.txt
└── run.py
```

## 6. Requirements and Setup

The source uses Python 3.10 or later. Dependencies are listed in
`requirements.txt`.

From the repository root:

```bash
python3 --version
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` with the settings for the provider you intend to use. `.env` is
ignored by Git; keep real credentials there and do not put them in
`.env.example`.

## 7. LLM Configuration

Configuration is loaded centrally from environment variables and, when
present, `.env` in the current working directory. `LLM_PROVIDER` accepts
`openai` or `ollama` and defaults to `openai`. Model names are supplied by the
user; none is hard-coded. `LLM_TIMEOUT_SECONDS` applies to either provider and
defaults to 30 seconds. It must be a positive finite number.

### OpenAI-compatible endpoint

All three `OPENAI_*` values below are required when `LLM_PROVIDER=openai`.
The base URL must be an HTTP(S) URL; the client appends
`/chat/completions`. The endpoint must support the chat-completions tool-calling
format used by the application.

```dotenv
LLM_PROVIDER=openai
OPENAI_API_KEY=replace-with-your-api-key
OPENAI_BASE_URL=https://api.openai.com/v1
OPENAI_MODEL=replace-with-your-model
LLM_TIMEOUT_SECONDS=30
```

### Local Ollama

`OLLAMA_MODEL` is required. `OLLAMA_BASE_URL` is optional and defaults to
`http://localhost:11434`; the adapter uses Ollama's native `/api/chat` endpoint.
The Ollama server must be running and the configured model must be available
locally. An API key is not used.

```dotenv
LLM_PROVIDER=ollama
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=replace-with-an-installed-model
LLM_TIMEOUT_SECONDS=30
```

Provider clients use synchronous HTTP. Importing or constructing a client does
not make a request; network access occurs when the agent calls the provider.
The adapters do not automatically retry failed provider requests.

## 8. Running the Application

Run commands from the repository root after activating the virtual environment
and configuring a provider:

```bash
python run.py --scene datasets/case_a.json --request "Find three routes and recommend the shortest." --out result.json
```

| Argument | Required | Description |
| --- | --- | --- |
| `--scene` | Yes | Path to a scene JSON file. |
| `--request` | Yes | Natural-language navigation request. |
| `--out` | Yes | Path for the result JSON file. |
| `--session` | No | Path for versioned effective-constraint state. |
| `--log` | No | JSONL event log path; defaults to `logs/events.jsonl`. |

Examples:

```bash
# Prefer greater obstacle clearance.
python run.py --scene datasets/case_a.json --request "Find three routes with at least 0.75 m obstacle clearance; prefer clearance." --out result-clearance.json

# Preserve accepted constraints between requests.
python run.py --scene datasets/case_a.json --request "Find three routes and recommend the shortest." --out result.json --session sessions/case-a.json

# Choose a custom event-log path.
python run.py --scene datasets/case_a.json --request "Find three routes and recommend the shortest." --out result.json --log logs/case-a.jsonl
```

The CLI rejects collisions between scene, output, session, and log paths. It
writes result JSON atomically. Completed non-error results return exit code
zero. An error result returns exit code 1 even when it was written successfully;
handled failures before a result can be built also return 1 and are reported on
standard error. Invalid command-line usage is rejected by `argparse` with exit
code 2.

## 9. Scene Input and Constraints

Scene files are JSON objects. Coordinates are three-element arrays ordered
`[x, y, z]`; distances and altitudes are in metres. The parser requires these
fields:

| Field | Meaning |
| --- | --- |
| `id` | Non-empty scene identifier. |
| `bounds` | Inclusive workspace AABB with `min` and `max` corners. |
| `start`, `goal` | Start and destination coordinates inside the bounds. |
| `max_altitude` | Maximum allowed waypoint `z` coordinate. |
| `max_distance` | Positive maximum route length. |
| `clearance` | Non-negative minimum distance from obstacles. |
| `obstacles` | Array of axis-aligned boxes, each with a unique `id`, `min`, and `max`. |
| `preference` | `shortest` or `clearance`. |

Example based on `datasets/case_a.json`:

```json
{
  "id": "A",
  "bounds": {
    "min": [0, 0, 0],
    "max": [10, 10, 10]
  },
  "start": [1, 5, 2],
  "goal": [9, 5, 2],
  "max_altitude": 9,
  "max_distance": 30,
  "clearance": 0.5,
  "obstacles": [
    {
      "id": "O1",
      "min": [4, 3, 0],
      "max": [6, 7, 5]
    }
  ],
  "preference": "shortest"
}
```

The supplied scenes are `datasets/case_a.json`, `datasets/case_b.json`, and
`datasets/case_c.json`; select one with `--scene`. A request may also refer to
a sibling case (for example, “use case B obstacles”). The CLI loads that case
as reference data; the active scene's start, goal, and bounds remain unchanged.

## 10. Natural-Language Requests and Tool Workflow

The agent exposes four allow-listed tools:

1. **`interpret_request`** — converts intent into a goal description, a
   requested route count from one to three, and supported constraint updates.
   Supported updates are preference, maximum altitude, maximum distance,
   clearance, and a complete replacement obstacle array. Omitted constraints
   are retained. The scene's start and goal coordinates are not tool-editable.
2. **`request_next_batch`** — requests exactly one generator call and validation
   cycle, then returns counts and validation-failure summaries.
3. **`inspect_planning`** — reads attempt and candidate counts, remaining
   attempts, whether an empty batch occurred, and whether the session finished.
4. **`finish_planning`** — finishes the planning session and invokes
   deterministic selection on accumulated candidates and validation results.

The agent sends tool calls to `NavigationToolExecutor`, which delegates route
work to the existing incremental session and planning service. The LLM can
choose when to request or inspect batches, but cannot supply route coordinates,
validation results, metrics, or rankings. The application returns tool results
to the conversation and builds the final result from the deterministic
selection outcome.

The CLI agent allows 24 LLM interactions by default, with a hard maximum of
100. Failed tool calls use a separate, request-wide counter: the first three
failures are returned to the LLM as tool errors, and a fourth ends the request.
Tool failures do not consume planning attempts; only a completed
generator-plus-validation batch does. Failed batch operations do not commit an
attempt.

## 11. Output Format

The CLI writes a JSON document validated against
[`schema/result.schema.json`](schema/result.schema.json), version `1.0`.
Important fields:

| Field | Meaning |
| --- | --- |
| `schema_version` | Result-contract version (`1.0`). |
| `scene_id`, `request` | Validated scene identifier and original request text. |
| `status` | Evidence-based outcome. |
| `preference` | Applied `shortest` or `clearance` preference; may be `null` for errors. |
| `constraints_applied` | Start, goal, limits, clearance, and applied obstacle IDs; `null` for errors. |
| `routes` | Up to three validated, ranked routes with waypoints, metrics, and validation checks. |
| `recommended_route_id` | ID of the rank-one route, or `null` when no route is selected. |
| `rejected_routes` | Optional in the schema; the serializer includes representable rejected candidates and failed checks. |
| `attempts`, `max_attempts` | Completed planning attempts and the fixed maximum of 12. |
| `shortfall` | Required for `partial`, `infeasible`, and `not_found`; omitted otherwise. |
| `error` | Required for `error` outcomes; omitted otherwise. |
| `explanation` | Result explanation, including recommendation metrics when available. |

`requested_route_count` (one to three) is retained only as interpretation
metadata and is not included in the final result. It does not change result
classification: `ok` always requires exactly three selected routes.

Statuses:

- `ok`: exactly three routes were selected, regardless of the requested route
  count.
- `partial`: one or two routes were selected and a supported shortfall is
  recorded. In the current agent workflow this occurs after all 12 planning
  attempts; its tools do not provide proof for an early partial result.
- `infeasible`: no routes were selected and explicit proof evidence is
  available. The result model supports this status, but the current agent
  workflow has no proof-producing tool and therefore does not emit it.
- `not_found`: no routes were selected after all 12 attempts were completed.
  This is not a proof of infeasibility. Empty batches count as attempts, but an
  empty batch by itself proves nothing.
- `error`: an execution or result-contract failure; no routes are included.

The following schema-validated example was generated by directly running the
Case A deterministic generator, validator, selector, and result builder for one
planning batch. It is representative deterministic output, not a captured
live-provider CLI run.

```json
{
  "schema_version": "1.0",
  "scene_id": "A",
  "request": "Find three routes and recommend the shortest.",
  "status": "ok",
  "preference": "shortest",
  "constraints_applied": {
    "start": [1.0, 5.0, 2.0],
    "goal": [9.0, 5.0, 2.0],
    "max_altitude": 9.0,
    "max_distance": 30.0,
    "clearance": 0.5,
    "obstacle_ids": ["O1"]
  },
  "routes": [
    {
      "id": "route-54e8c509be510ab84848d8ba22e378577f0d613864dbfeaf1677acab16b8085f",
      "rank": 1,
      "waypoints": [[1.0, 5.0, 2.0], [1.0, 2.4, 2.0], [9.0, 2.4, 2.0], [9.0, 5.0, 2.0]],
      "length_m": 13.2,
      "min_clearance_m": 0.6,
      "validation": {
        "status": "valid",
        "checks": {
          "obstacle_clearance": true,
          "bounds": true,
          "altitude": true,
          "distance": true
        }
      }
    },
    {
      "id": "route-335e2aef726da36e81e381c229b852b14c47438c22507aa797b47fa069aad89c",
      "rank": 2,
      "waypoints": [[1.0, 5.0, 2.0], [1.0, 7.6, 2.0], [9.0, 7.6, 2.0], [9.0, 5.0, 2.0]],
      "length_m": 13.2,
      "min_clearance_m": 0.6,
      "validation": {
        "status": "valid",
        "checks": {
          "obstacle_clearance": true,
          "bounds": true,
          "altitude": true,
          "distance": true
        }
      }
    },
    {
      "id": "route-dba07e9939947eba38dfff0697ddfcf700e9e9cea9b4b090186e2ca52d8a7fdd",
      "rank": 3,
      "waypoints": [[1.0, 5.0, 2.0], [1.0, 9.5, 2.0], [9.0, 9.5, 2.0], [9.0, 5.0, 2.0]],
      "length_m": 17.0,
      "min_clearance_m": 2.5,
      "validation": {
        "status": "valid",
        "checks": {
          "obstacle_clearance": true,
          "bounds": true,
          "altitude": true,
          "distance": true
        }
      }
    }
  ],
  "recommended_route_id": "route-54e8c509be510ab84848d8ba22e378577f0d613864dbfeaf1677acab16b8085f",
  "rejected_routes": [
    {
      "id": "route-da6f41d5b7e56ae85b580253394399b10d13b36a3b21d7e07afe9133fcfd9c50",
      "waypoints": [[1.0, 5.0, 2.0], [9.0, 5.0, 2.0]],
      "failed_checks": ["obstacle_clearance"]
    }
  ],
  "attempts": 1,
  "max_attempts": 12,
  "explanation": "Recommended route-54e8c509be510ab84848d8ba22e378577f0d613864dbfeaf1677acab16b8085f as rank 1 for shortest: Recommended route-54e8c509be510ab84848d8ba22e378577f0d613864dbfeaf1677acab16b8085f: 13.200 m length, 0.600 m minimum clearance."
}
```

## 12. Session Persistence

`--session` enables version-1 JSON persistence of the effective constraints:
maximum altitude, maximum distance, clearance, preference, and obstacle
definitions. The file also records the scene ID, a fingerprint of the original
scene inputs, the last request correlation ID, and the last non-error result
status. It does not store prompts, conversation history, route candidates, or
provider credentials.

On startup, the session store checks the version, scene ID, and original-scene
fingerprint, then validates the stored constraints by constructing a scene.
An incompatible or malformed session is rejected. On completion, the CLI saves
the updated constraints only after a non-error result has been serialized and
written. The effective scene must retain the original scene ID, bounds, start,
and goal.

Session writes use a temporary file beside the destination and replace the
destination only after the write completes. This prevents a failed write from
leaving a partially written session file.

```bash
python run.py --scene datasets/case_a.json --request "Use clearance preference and keep at least 0.75 m clearance." --out result.json --session sessions/case-a.json
```

## 13. Telemetry and Logging

The CLI writes append-only JSON Lines events to `logs/events.jsonl` by default.
Use `--log path/to/events.jsonl` to choose another location; parent directories
are created as needed.

Events cover request and scene lifecycle, session load/save, LLM requests and
responses, tool invocation/results, planning attempts, candidate validation,
budget exhaustion, final selection, serialization, and request completion or
failure. Records include a UTC timestamp and request correlation ID, with
scene ID, attempt number, tool name, success state, and safe summary details
where applicable.

Raw user requests, assistant responses, tool arguments, tool-call IDs, and
provider credentials are deliberately excluded. If an event-log write raises
an I/O error, the CLI warns on standard error, disables further event writes,
and continues without changing the navigation result.

## 14. Testing

Run the complete offline test suite from the repository root:

```bash
python -m pytest -q
```

Unit tests cover domain validation, geometry, candidate generation, route
validation and selection, planning limits, result serialization, LLM
configuration, provider payloads, and malformed provider responses.
Integration tests cover CLI behavior, session persistence, path safety, event
logging, and failure handling. Provider tests use mocked HTTP transports and
do not require credentials, a running Ollama server, or external network
access.

The current verified suite contains 306 passing tests. No live API integration
test is part of this suite.

## 15. Limitations and Assumptions

- Planning is bounded to 12 completed generator-plus-validation attempts. The
  generator proposes from a finite pool capped at 128 candidates, returns at
  most 12 candidates per call, and samples at most 12 corridor coordinates per
  axis. It is not an exhaustive search.
- `not_found` means no selected route was found within the attempt budget; it
  does not establish that no feasible route exists. The current agent workflow
  has no proof-producing tool, so it does not produce `infeasible` results.
- An empty successful batch consumes one planning attempt. Failed generation
  or validation operations do not commit an attempt. The LLM interaction and
  tool-failure retry limits are separate budgets.
- `requested_route_count` (one to three) is interpretation metadata only and
  is not serialized. The result contract allows up to three selected routes
  and defines `ok` as exactly three, even when fewer were requested.
- A route in a scene with no obstacles has undefined `min_clearance_m` in the
  domain model. The supplied result schema requires that field to be numeric,
  so the serializer rejects successful route output with undefined clearance
  rather than inventing a value.
- A live provider must be configured and reachable. OpenAI-compatible endpoints
  must support the expected tool-calling format; Ollama requires a running local
  server and installed model. Provider requests have a timeout but no automatic
  retry.
- The result schema requires a non-empty `scene_id`, so failures before a valid
  scene identifier is available cannot be written as schema-valid result
  documents.
- If session persistence fails after result output has been written, the CLI
  returns a nonzero exit code; the already-written result remains available.

## 16. Future Improvements

Potential future work, not implemented in this project:

- Add a deterministic proof-producing analysis before emitting `infeasible`.
- Reconcile the schema's numeric clearance requirement with obstacle-free
  scenes.
- Add provider-specific integration tests that run only in explicitly
  configured environments.
- Add session migration tooling if the persisted session format changes.

## 17. Author

**Asif Ali**

B.Tech, Computer Science and Engineering

Indian Institute of Information Technology Vadodara (IIIT Vadodara)
