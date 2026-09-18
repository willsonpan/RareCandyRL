"""Effect handler registries.

Each registry maps an id to a dict of event-name -> handler.  Handlers are
plain functions ``fn(battle, holder, state, *args)`` where ``holder`` is the
Pokemon (or Side) the effect is attached to and ``state`` is the effect's
mutable state dict (``None`` for abilities/items).  Returning ``False`` from a
"try"-style event blocks the action; returning a value from a "modify"-style
event replaces the value.
"""

from .abilities import ABILITIES
from .conditions import CONDITIONS, SIDE_CONDITIONS, WEATHERS
from .items import ITEMS
from .moves import MOVES

__all__ = ["ABILITIES", "CONDITIONS", "ITEMS", "MOVES", "SIDE_CONDITIONS", "WEATHERS"]
