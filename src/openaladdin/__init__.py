"""OpenALADDIN — open-source investment management and risk analytics engine.

An independent, educational reimplementation of standard financial algorithms
(portfolio valuation, VaR/ES, attribution, fixed-income analytics, optimization).
Not affiliated with or endorsed by BlackRock.
"""

from __future__ import annotations

__version__ = "0.1.0"

from .portfolio import Portfolio, Position

__all__ = ["Portfolio", "Position", "__version__"]
