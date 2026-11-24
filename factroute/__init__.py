"""FactRoute — evidence-aware supervision routing for medical report generation.

Layer direction (enforced by convention, see AGENTS.md):
data -> prompts -> models -> losses -> training -> evaluation -> analysis.
Never import entry scripts (scripts/*) from this package.
"""
__version__ = "0.1.0"
