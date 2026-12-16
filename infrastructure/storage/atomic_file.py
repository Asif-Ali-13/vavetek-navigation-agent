"""Atomic UTF-8 text replacement for local result and state files."""

import os
from pathlib import Path
import tempfile


def write_atomic_text(path: str | Path, text: str) -> None:
    """Write text beside its destination and replace it only when complete."""
    destination = Path(path)
    if not isinstance(text, str):
        raise TypeError("text must be a string.")

    temporary_path: Path | None = None
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary_path = Path(stream.name)
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, destination)
    except BaseException:
        if temporary_path is not None:
            try:
                temporary_path.unlink()
            except FileNotFoundError:
                pass
        raise
