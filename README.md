# Vavetek Navigation Agent — Phase 1

This project establishes the domain models, JSON scene parser, and exact
Euclidean geometry utilities for the navigation agent. Route generation,
ranking, LLM integration, and command-line execution are intentionally outside
this phase.

## Project structure

- `domain/`: immutable scene, point, bounds, and obstacle models with invariants.
- `application/interfaces/`: geometry protocol for dependency inversion.
- `infrastructure/geometry/`: Euclidean implementation of the protocol.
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
