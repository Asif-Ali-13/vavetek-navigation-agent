# Vavetek Navigation Agent — Phase 7 CLI Integration

This project establishes the domain models, JSON scene parser, exact Euclidean
geometry utilities, deterministic geometric route-candidate generation, and
independent route validation and selection. Phase 5C adds immutable final-result
models, result construction, JSON serialization, and validation against the
assignment schema. Phase 6A adds provider-neutral LLM/tool contracts and an
incremental planning API. Phase 6B adds configurable OpenAI-compatible and
native Ollama provider clients. Phase 6C connects them through a bounded
application-level agent loop and allow-listed deterministic tools. Phase 7 adds
a command-line entry point, safe versioned session persistence, atomic result
and session writes, and structured JSONL event logging.

## Project structure

- `domain/`: immutable scene, point, bounds, and obstacle models with invariants.
- `application/interfaces/`: geometry protocol for dependency inversion.
- `application/interfaces/route_generator.py`: route-generation protocol.
- `application/interfaces/route_selector.py`: route-selection protocol.
- `application/interfaces/route_validator.py`: route-validation protocol.
- `application/interfaces/llm_client.py`: provider-neutral LLM completion protocol.
- `application/interfaces/tool_executor.py`: allow-listed tool execution protocol.
- `application/navigation_agent.py`: bounded LLM conversation and tool-call loop.
- `application/navigation_tool_executor.py`: request interpretation,
  incremental-planning, inspection, and deterministic finish tools.
- `run.py`: CLI composition root for providers, navigation services, session
  state, result serialization, and output files.
- `application/llm_contracts.py`: immutable messages, tool contracts, request
  interpretation, and constraint-update models.
- `application/incremental_planning.py`: immutable planning snapshots and
  session-owned attempt accounting.
- `application/planning_limits.py`: shared planning, tool-retry, and LLM
  interaction limits.
- `infrastructure/llm/`: validated provider configuration, strict contract
  conversion, and OpenAI-compatible/Ollama HTTP adapters.
- `application/route_planning_service.py`: one-call batch generation and
  validation orchestration with an immutable, ID-matched result.
- `application/navigation_orchestrator.py`: bounded planning attempts and
  delegation of accumulated candidates and validation results to selection.
- `application/result_models.py`: immutable final-result, shortfall, error,
  constraint, and route-output models.
- `application/result_builder.py`: status-safe construction from explicit
  request context, scene, navigation evidence, and proof/error information.
- `domain/models/route_candidate.py`: immutable candidate waypoints.
- `domain/models/route_selection_result.py`: immutable ranked selection results.
- `domain/models/route_validation_result.py`: immutable validation checks and
  metrics.
- `infrastructure/geometry/`: Euclidean implementation of the protocol.
- `infrastructure/route_generation/`: deterministic direct, corridor, and
  altitude candidate proposals.
- `infrastructure/selection/`: deterministic ranking and route distinctness.
- `infrastructure/validation/`: deterministic route validator using the
  geometry abstraction.
- `infrastructure/parsers/`: JSON-to-domain scene parser.
- `infrastructure/serialization/`: assignment JSON serializer and supplied
  JSON Schema validator.
- `infrastructure/session_store.py`: validated versioned effective-constraint
  state; it does not persist prompts, route candidates, or provider secrets.
- `infrastructure/storage/atomic_file.py`: same-directory atomic text writes.
- `infrastructure/telemetry/jsonl_event_logger.py`: append-only structured
  operational events without raw prompts or provider responses.
- `datasets/`: the three supplied public scene inputs.
- `tests/unit/` and `tests/integration/`: focused unit coverage and offline
  CLI/session/logging integration tests.

## Setup and tests

Use Python 3.10 or newer:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest tests/unit -v
```

On macOS, `python` may not be available until the virtual environment is
activated. From the project directory, you can also run the tests directly
without activation with `./.venv/bin/python -m pytest tests/unit -v`.

## LLM provider configuration

Provider settings are read centrally from environment variables or a local
`.env` file. Copy `.env.example` to `.env`, then fill in the values for the
provider selected by `LLM_PROVIDER`. The `.env` file is ignored by Git; never
put real credentials in `.env.example` or commit them.

```dotenv
LLM_PROVIDER=openai
LLM_TIMEOUT_SECONDS=30
OPENAI_API_KEY=replace-with-your-api-key
OPENAI_BASE_URL=https://api.openai.com/v1
OPENAI_MODEL=replace-with-your-model

OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=replace-with-your-local-model
```

For an OpenAI-compatible service, set `LLM_PROVIDER=openai` and provide its API
key, API base URL (for example `https://api.example.com/v1`), and model name.
The client sends requests to `/chat/completions` below that base URL.

For local Ollama, set `LLM_PROVIDER=ollama`, ensure the Ollama server is running,
and set `OLLAMA_MODEL` to an installed model. `OLLAMA_BASE_URL` defaults to
`http://localhost:11434`; the native `/api/chat` interface is used, including
its documented [tool-definition and tool-call format](https://docs.ollama.com/api/chat).
Ollama's documented tool-call objects do not include call IDs; the adapter
assigns local IDs when needed. For tool-result messages it resolves the call ID
against the preceding assistant calls and includes the matching `tool_name`;
unmatched or out-of-order results are rejected.

The provider clients use synchronous HTTP with a configurable timeout. Creating
or importing a provider client does not make a network request; a request is
made only when `LLMClient.complete()` is called. Unit tests use mocked HTTP
transports and run without credentials, an Ollama server, or external network
access.
Run unit tests with `python -m pytest tests/unit -v`; no provider credentials
are needed.

Phase 6B provides provider connectivity and contract conversion only. It does
not include session persistence or the CLI/file-writing entry point.

## Phase 6C agent workflow

`NavigationAgent.run(request, scene)` returns an immutable
`FinalNavigationResult`. The caller can serialize it with the existing
`ResultSerializer` and supplied schema. The agent coordinates the LLM only; it
does not calculate coordinates, route geometry, metrics, validation, ranking,
or feasibility proofs.

```text
Natural-language request
  -> NavigationAgent + provider-neutral LLMClient
  -> allow-listed NavigationToolExecutor
  -> IncrementalPlanningSession
  -> RoutePlanningService -> deterministic generator + validator
  -> deterministic RouteSelector -> ResultBuilder
  -> FinalNavigationResult -> caller's ResultSerializer
```

The LLM receives four tools:

| Tool | Responsibility |
| --- | --- |
| `interpret_request` | Return a structured goal, requested route count (1–3), and only supported constraint updates. The existing scene start and goal coordinates cannot be changed through this tool. |
| `request_next_batch` | Complete exactly one generator-plus-validation attempt and return counts, failure reasons, and budget state. |
| `inspect_planning` | Read attempt, candidate, validity, empty-batch, and session-finished summaries. |
| `finish_planning` | Invoke the existing session finish operation and deterministic selector once. |

Unspecified constraints are retained from the input scene. Obstacle updates
must use the supported obstacle ID and min/max-coordinate form; arbitrary scene
fields are rejected. Tool results are correlated to call IDs and returned as
structured JSON text. Unknown tools, invalid arguments, exhausted limits, and
incomplete final results produce controlled errors rather than fabricated
routes or success statuses.

Planning and LLM interaction limits are independent. Each completed batch,
including an empty batch, consumes one of the 12 planning attempts; a failed
generator-plus-validation operation does not consume an attempt. The agent
defaults to 24 LLM interactions and accepts an `interaction_limit` from 1 to
100 when constructed. Failed tool calls have at most three retry opportunities
per request, counted separately from planning attempts. Once the planning
budget is exhausted, the agent finalizes through deterministic selection; an
empty batch or exhausted budget is never reported as proof of infeasibility.

The requested route count is retained as interpretation metadata. To preserve
the existing Phase 5C output contract, deterministic selection may return up
to three routes, and `ok` continues to require exactly three. No result model,
schema, or serializer semantics were changed for this phase.

Example interaction: the model calls `interpret_request`, inspects the initial
state if needed, requests one batch, reviews validation failures, optionally
requests another batch, then calls `finish_planning`. If it stops with ordinary
text, the agent only returns a result if deterministic finalization satisfies
the existing result contract; otherwise it returns a controlled error.

Run the existing offline unit suite with
`./.venv/bin/python -m pytest tests/unit -q`. Provider tests use mocked HTTP
transports; agent tests use scripted LLM clients and deterministic test doubles,
so no credentials, Ollama server, or external network are needed.

## Phase 7 command line, sessions, and event logs

The CLI accepts a scene file, a natural-language request, and a result path.
It uses the configured LLM provider described above:

```bash
./.venv/bin/python run.py \
  --scene datasets/case_a.json \
  --request "Find three routes with at least 0.75 m clearance." \
  --out output/case_a-result.json \
  --session sessions/case_a.json \
  --log logs/events.jsonl
```

`--session` is optional. When provided, its versioned JSON file preserves only
validated effective constraints and safe request metadata for the matching
scene. It does not store raw requests, conversation history, candidates,
routes, or credentials. Scene identity and fixed geometry are checked before
state is reused; malformed, unsupported, or mismatched session files are
rejected rather than silently reset. Session state is atomically replaced only
after a completed non-error result has been serialized and written.

`--log` defaults to `logs/events.jsonl`. Each line is a strict JSON event with
a UTC timestamp and request correlation ID. Events record operational
milestones, attempt numbers, counts, validation outcomes, and result status;
they do not record request text, assistant responses, tool arguments, or
provider credentials. Logging I/O failures produce a warning and disable
further log writes without changing a navigation result. Output, scene,
session, and log paths are checked to prevent one file from overwriting another.

The CLI writes valid result JSON atomically. It returns zero for completed
non-error statuses (`ok`, `partial`, `infeasible`, or `not_found`) and nonzero
for execution or error results. A truthful error result is written when the
result contract can represent the failure; failures before a result can be
built are reported on standard error.

Case references such as “case B” resolve to `case_b.json` beside the selected
scene file. The reference catalog supplies only supported constraint values;
the active scene's start, goal, and bounds remain unchanged.

Run all offline tests, including the CLI/session/logging integration tests, with:

```bash
./.venv/bin/python -m pytest -q
```

Tests use scripted LLM clients and deterministic test doubles. They require no
provider credentials, running Ollama server, or external network access.

The segment-to-AABB operation partitions the segment parameter interval at
every crossing of an AABB face. Within each interval, the set of coordinates
outside the box is fixed and squared distance is a convex quadratic; its
stationary point and interval endpoints therefore contain the minimum. This
handles intersections, tangencies, parallel and degenerate segments without
sampling. Geometry calculations use Python's IEEE 754 double-precision floats:
ordinary floating-point rounding still applies, and a distance or route length
outside the representable finite range raises `DomainValidationError` rather
than returning infinity or a misleading value.

The parser accepts additional scene-object fields and validates all required
fields. `max_altitude` is treated as the assignment specifies: a finite upper
limit for waypoint z-coordinates, not a scene-model restriction on start or
goal altitude.

The geometric generator proposes direct routes, single-axis and altitude
corridors, and deterministic two-axis multi-bend combinations. It samples at
most 12 corridor coordinates per axis and caps its distinct candidate pool at
128 routes per scene; a call returns up to 12 unseen routes. Pagination filters
the complete bounded pool against `previously_generated` before taking a batch,
so prior candidates cannot consume batch slots and hide unseen routes. Callers
must pass the cumulative generated candidates on each call. An empty result
means no unseen routes remain in this bounded pool.

These are proposals, not validated routes: obstacle intersections, clearance,
and maximum route distance are left to later phases. If either endpoint exceeds
the altitude limit, the generator returns no candidates because it cannot
satisfy both endpoint and waypoint constraints.

One assignment attempt is one route-generator call followed by its
corresponding validation cycle; a request is limited to 12 such attempts. If
the generator returns a batch, the application handles the candidates in that
batch within the same validation cycle. The attempt counter increments once
for the call-and-cycle pair, not once per candidate. A later route-generator
call starts the next attempt, and the application stops after 12 pairs. The
route generator does not enforce attempt accounting; the application layer is
responsible for this limit.

`RoutePlanningService` coordinates one generator call and validation cycle.
`IncrementalPlanningSession` owns the planning-attempt count and commits a batch
only after generation and validation both complete. A completed empty batch
counts as an attempt, but is not evidence of infeasibility. The session returns
immutable snapshots so an external agent can inspect accumulated results before
requesting another batch or finishing with deterministic selection. There are
at most 12 completed attempts per session; the 13th batch request is rejected.
`NavigationOrchestrator.plan_routes()` remains a compatibility wrapper that
continues to request batches through the full 12-attempt limit before selection.

Failed tool-call retries are a separate policy limit of three retries; Phase 6A
defines the shared limit but does not implement retry execution. A failed
generator-plus-validation operation does not commit candidates, validations, or
a planning attempt. Neither an empty batch nor exhaustion of the deterministic
generator's bounded proposal pool proves scene infeasibility.

`GeometricRouteValidator` checks the waypoint count, endpoints, bounds,
altitude, obstacle clearance, and route distance. Bounds and altitude are
checked at each waypoint; the straight segment between compliant endpoints
remains in the convex scene bounds and below the altitude cap. Obstacle
clearance uses the exact segment-to-AABB geometry service, with a 1e-6 m
tolerance; the maximum-distance check uses the same tolerance. Length and
minimum clearance are rounded to three decimal places in the validation result.
For a scene with no obstacles, the clearance check passes vacuously and
`min_clearance_m` is `null` in the domain result because the minimum over an
empty obstacle set is undefined.

## Phase 5C result contract

`ResultBuilder` consumes the request, validated scene (when available),
`NavigationResult`, and explicit shortfall or error evidence. It does not rerun
generation, validation, or selection. It returns an immutable
`FinalNavigationResult`; the `ResultSerializer` maps that model to JSON and
validates it with the supplied schema. Serialization returns JSON text; the
Phase 7 CLI writes it atomically using the schema at `schema/result.schema.json`.

Statuses are evidence-gated: three selected routes produce `ok`; one or two
produce `partial` with a supplied proof or the 12-attempt budget shortfall;
`infeasible` requires explicit proof evidence; `not_found` requires zero
selected routes and 12 actual attempts; errors produce no routes and carry an
error object. Empty batches are never used as infeasibility proof. The first
empty-batch attempt is preserved on `NavigationResult`, separately from the
actual attempt count.

The supplied schema has two unresolved representation limits, and this code
does not alter the schema or invent values:

- The validator correctly keeps `min_clearance_m` as `null` when no obstacles
  exist, while the schema requires a number. The result model preserves `None`;
  the serializer raises `ResultSerializationError` rather than emitting an
  invalid or fabricated metric.
- The schema requires a non-empty `scene_id` even for errors. The builder
  preserves a valid raw ID, but raises `ResultContractError` when none exists;
  it does not synthesize one.

Rejected routes are optional. The builder includes only routes whose complete
failed-check list is supported by the schema and whose waypoint count is within
the schema range. Other rejected candidates are omitted, not relabeled or
partially reported.

The CLI uses the supplied schema unchanged. Other callers can provide the
schema path to `ResultSchemaValidator`.

`GeometricRouteSelector` considers only candidates whose matching validation
result is valid. It selects the highest-ranked mutually distinct set of up to
three routes, not merely three different waypoint sequences. It samples each
segment including endpoints and boundaries, with consecutive sample spacing no
greater than 0.02 m. A route pair is distinct when at least one sample on
either route is at least 1.5 m from every sample on the other. Samples are
reused and indexed in 1.5 m spatial cells; exact distances in neighboring
cells are checked through `GeometryService`. For S and T samples, a pair check
is O(S + T + Q) on average, where Q is the number of nearby sample pairs
examined, and O(S*T) in the worst case.

Selection recomputes unrounded length and minimum clearance through
`GeometryService`: Phase 3 reports those metrics rounded to three decimals,
which is not sufficiently precise to apply the 0.001 m primary tie tolerance
consistently. The validation result still decides validity; the recomputation
is only for ranking and uses the same geometry abstraction.

For `shortest`, routes are ranked by ascending length; for `clearance`, they
are ranked by descending minimum obstacle clearance. Primary values within
0.001 m, including the boundary, are tied. A tie is resolved by greater
absolute clearance for `shortest` or shorter length for `clearance`, then fewer
waypoints, then lexicographic waypoint order. Candidate ID is only a final
deterministic fallback when all specified criteria match.

To avoid a non-transitive pairwise tolerance comparator, tie groups are formed
from the best remaining primary value as an anchor; following values within
0.001 m of that anchor join the group. This means a chain of overlapping
near-ties does not merge candidates outside the anchor's tolerance. If minimum
clearance is undefined because the scene has no obstacles, clearance preference
falls back to shorter length without assigning a synthetic clearance value;
the reported minimum clearance remains null.
