"""Signal routing policies for ``BookSignalSource``.

Direct routing emits closes before opens without book hooks. Book routing
gates closes and opens through ``PortfolioBook`` hooks (``should_close``,
``rank_opens``, ``should_open``) using a fresh ``PortfolioContext`` per
candidate.

Core Classes:
    SignalRouting: Abstract base for signal admission.
    DirectRouting: Pass-through routing (closes before opens).
    BookRouting: ``PortfolioBook``-gated routing.
"""

from trade.backtester_.event_driven.routing.base import SignalRouting
from trade.backtester_.event_driven.routing.book import BookRouting
from trade.backtester_.event_driven.routing.direct import DirectRouting

__all__ = ["BookRouting", "DirectRouting", "SignalRouting"]
