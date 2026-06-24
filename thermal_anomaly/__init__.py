"""Thermal anomaly detector — hot, on-cell anomalies on solar panels.

Pipeline (design §1): load → profile → preprocess → segment → score →
characterize → report. This package currently implements `load`, `preprocess`
(two-signal, keyed disk cache), and `segment` (classical + degraded fallback),
wired into the batch run (S1–S3).
"""

__version__ = "0.1.0"
