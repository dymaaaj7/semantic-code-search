from dataclasses import dataclass, field


@dataclass
class Item:
    name: str
    price_cents: int
    quantity: int = 1


@dataclass
class Cart:
    """A shopping cart."""

    items: list[Item] = field(default_factory=list)

    def add(self, item: Item) -> None:
        self.items.append(item)

    @property
    def total_cents(self) -> int:
        """Sum of price times quantity for every item."""
        return sum(i.price_cents * i.quantity for i in self.items)

    def apply_discount(
        self,
        percent: float,
    ) -> int:
        def clamp(value: float) -> float:
            return max(0.0, min(100.0, value))

        return round(self.total_cents * (1 - clamp(percent) / 100))
