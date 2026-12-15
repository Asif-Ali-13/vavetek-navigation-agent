# Vavetek Navigation Agent — Phases 1 and 2

This project establishes the domain models, JSON scene parser, exact Euclidean
geometry utilities, and deterministic geometric route-candidate generation.
Candidate routes are proposals only; independent validation and ranking,
LLM integration, and command-line execution remain outside these phases.

## Project structure

- `domain/`: immutable scene, point, bounds, and obstacle models with invariants.
- `application/interfaces/`: geometry protocol for dependency inversion.
- `application/interfaces/route_generator.py`: route-generation protocol.
- `domain/models/route_candidate.py`: immutable candidate waypoints.
- `infrastructure/geometry/`: Euclidean implementation of the protocol.
- `infrastructure/route_generation/`: deterministic direct, corridor, and
  altitude candidate proposals.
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
generator itself does not implement validation or enforce this limit.

Different waypoint sequences are not necessarily geometrically distinct
routes. Final route selection must enforce the assignment's 1.5 m separation
rule by sampling both routes in both directions at 0.02 m intervals. The
generator supplies direct, single-corridor, altitude, and multi-bend variations
to give that later selector a reasonable choice; it does not rank or select
routes.
