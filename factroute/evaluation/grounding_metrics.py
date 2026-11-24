"""Grounding metrics — PLANNED (Phase 4+, NOT_RUN in the authorised scope).

This project's protocol uses NO pixel-level or region-level annotation
(spec §1 goal statement). Phrase-grounding therefore cannot be measured
without new annotations; do not fake it with attention maps."""
class GroundingNotAvailable(NotImplementedError):
    pass


def grounding_metrics(*args, **kwargs):
    raise GroundingNotAvailable(
        "grounding metrics require spatial annotations that this project "
        "deliberately avoids; mark NOT_RUN in reports")
