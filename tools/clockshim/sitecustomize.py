"""
Test-only shim: pin the wall clock so recall becomes bit-reproducible.

CPython imports ``sitecustomize`` automatically at interpreter startup, before any
application code runs, so putting this directory first on ``PYTHONPATH`` freezes
the clock for a child process without touching either source tree. That matters
here because the legacy tree must stay unmodified for the comparison to mean
anything.

Why freezing is necessary: the engine's Live Prefrontal Circadian Clock injects
``当前时间：<second-resolution timestamp>`` into the three neutral prompts that
``_get_hidden_resting_unit`` uses to build the ``DIFF_COS`` resting baseline. The
baseline is cached per process, so a single server is perfectly self-consistent —
but two processes started a second apart compute slightly different ``h_rest``
vectors, which shifts ``diff_cos`` in the 4th decimal and can swap two near-tied
hits. That is correct, intended behaviour for a time-aware memory, and it is
identical in both trees; it just makes an exact cross-process diff impossible
unless both sides agree on "now".

Activated only when ``NEURO_FREEZE_CLOCK`` holds a POSIX timestamp. Never set in
production.
"""

import os

_frozen = os.environ.get("NEURO_FREEZE_CLOCK")
if _frozen:
    import datetime as _datetime
    import time as _time

    _at = float(_frozen)

    _time.time = lambda: _at  # type: ignore[assignment]

    class _FrozenDateTime(_datetime.datetime):
        @classmethod
        def now(cls, tz=None):  # noqa: D102
            return cls.fromtimestamp(_at, tz)

        @classmethod
        def utcnow(cls):  # noqa: D102
            return cls.utcfromtimestamp(_at)

        @classmethod
        def today(cls):  # noqa: D102
            return cls.fromtimestamp(_at)

    _datetime.datetime = _FrozenDateTime  # type: ignore[misc]
