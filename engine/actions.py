"""Player decisions and decision requests."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Action:
    """A player's decision.

    kind:
      "move"     use move slot ``index`` (0-3); ``index == -1`` means Struggle
      "switch"   switch to team member ``index``
      "recharge" Hyper Beam recharge turn (the only legal action that turn)
      "item"     use bag item ``item_id`` on team member ``index`` (bag_items rule)
    """

    kind: str
    index: int = 0
    move_id: str | None = field(default=None, compare=False)
    item_id: str | None = None

    @staticmethod
    def move(index: int, move_id: str | None = None) -> "Action":
        return Action("move", index, move_id)

    @staticmethod
    def switch(index: int) -> "Action":
        return Action("switch", index)

    @staticmethod
    def item(item_id: str, index: int) -> "Action":
        return Action("item", index, None, item_id)

    @staticmethod
    def struggle() -> "Action":
        return Action("move", -1, "struggle")

    @staticmethod
    def recharge() -> "Action":
        return Action("recharge", 0)

    def __str__(self) -> str:
        if self.kind == "move":
            return f"move:{self.move_id or self.index}"
        if self.kind == "switch":
            return f"switch:{self.index}"
        if self.kind == "item":
            return f"item:{self.item_id}->{self.index}"
        return self.kind


@dataclass(frozen=True)
class Request:
    """What the battle is asking a side for.

    kind:
      "move"    normal turn: choose a move or a switch
      "switch"  a replacement is required (after a faint, or Baton Pass)
      "preview" Team Preview: choose which Pokemon to send out first
      "wait"    nothing to decide right now
      "end"     the battle is over
    """

    kind: str
    actions: tuple[Action, ...] = ()

    @property
    def can_switch(self) -> bool:
        return any(a.kind == "switch" for a in self.actions)
