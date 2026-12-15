# Vavetek Navigation Agent — Phases 1–5B

This project establishes the domain models, JSON scene parser, exact Euclidean
geometry utilities, deterministic geometric route-candidate generation, and
independent route validation and selection. LLM integration and command-line
execution remain outside these phases.

## Project structure

- `domain/`: immutable scene, point, bounds, and obstacle models with invariants.
- `application/interfaces/`: geometry protocol for dependency inversion.
- `application/interfaces/route_generator.py`: route-generation protocol.
- `application/interfaces/route_selector.py`: route-selection protocol.
- `application/interfaces/route_validator.py`: route-validation protocol.
- `application/route_planning_service.py`: one-call batch generation and
  validation orchestration with an immutable, ID-matched result.
- `application/navigation_orchestrator.py`: bounded planning attempts and
  delegation of accumulated candidates and validation results to selection.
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
- `datasets/`: the three supplied public scene inputs.
- `tests/unit/`: focused model, parser, and geometry tests.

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
`NavigationOrchestrator` invokes it for up to 12 successful logical attempts,
passing all prior candidates each time. Planning stops when a batch is empty or
the attempt limit is reached, after which all candidates and their matching
validation results are passed to the selector. An empty batch or exhausted
attempt budget is not a proof of scene infeasibility.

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

The current result schema needs review before serialization of all Phase 3
results: it requires numeric `min_clearance_m` even when there are no obstacles,
and its rejected-route `failed_checks` values cannot express failed waypoint
count or start/goal checks. Do not substitute misleading metrics or check
names; resolve these schema cases in the application/output phase.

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

Primary metrics are ordered exactly (length ascending for `shortest`, clearance
descending for `clearance`). To avoid a non-transitive pairwise tolerance
comparator, tie groups are formed from the best remaining primary value as an
anchor; following values within 0.001 m of that anchor join the group. Each
group is then ordered by clearance/length descending, fewer waypoints,
lexicographic waypoint order, and candidate ID. This is deterministic even
when tolerance relationships overlap. If clearance is unavailable because the
scene has no obstacles, clearance preference falls back to shorter length and
the ratio is unavailable; a zero-length route also has an unavailable ratio
instead of dividing by zero.

These ranking rules apply to both preferences: shortest length or greatest
minimum clearance is the primary metric, with values within 0.001 m treated as
tied. Ties are resolved by clearance/length descending, fewer waypoints, then
lexicographic waypoint order. The anchored tie-group strategy above applies
this tolerance deterministically without relying on a non-transitive
pairwise comparator.
