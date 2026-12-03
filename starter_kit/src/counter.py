from __future__ import annotations

from collections.abc import Iterable


class LineCounter:
    """Считать входы и выходы через конечный отрезок start → end.

    start, end — координаты концов в пикселях. entry_direction задаёт вход:
    "negative_to_positive" или "positive_to_negative" по знаку векторного
    произведения (end - start) и (center - start). Для горизонтальной линии
    слева направо первое значение соответствует движению сверху вниз.
    initial_occupancy — начальная заполненность. Создайте открытые счётчики
    entered и exited; начальное значение обоих равно нулю.
    """

    def __init__(
        self,
        start: tuple[float, float],
        end: tuple[float, float],
        entry_direction: str = "negative_to_positive",
        initial_occupancy: int = 0,
    ) -> None:
        
        if start == end:
            raise ValueError("Line endpoints must be different")

        if entry_direction not in (
            "negative_to_positive",
            "positive_to_negative"
        ):
            raise ValueError("Invalid entry_direction")

        self.start = start
        self.end = end
        self.entry_direction = entry_direction
        self.initial_occupancy = initial_occupancy

        self.entered = 0
        self.exited = 0

        self.last_positions = {}
        self.counted_events = set()

        
    @property
    def current(self) -> int:
        return self.initial_occupancy + self.entered - self.exited

    def _side(self, center: Iterable[float]) -> float:
        ax, ay = self.start
        bx, by = self.end
        px, py = center

        return (bx - ax) * (py - ay) - (by - ay) * (px - ax)

    def observe(self, track_id: int, center: Iterable[float], measured: bool = True) -> str | None:
        """Принять центр трека и вернуть "entered", "exited" либо None.

        measured=False означает прогноз: он не подтверждает пересечение.
        Считайте каждое направление не более одного раза для одного ID.
        Точка точно на линии не должна стирать последнее положение вне неё.
        """
        if not measured:
            return None

        center = tuple(center)
        current_side = self._side(center)

        if current_side == 0:
            return None
        previous = self.last_positions.get(track_id)
        self.last_positions[track_id] = center

        if previous is None:
            return None

        previous_side = self._side(previous)

        if previous_side * current_side >= 0:
            return None

        t = previous_side / (previous_side - current_side)

        ix = previous[0] + t * (center[0] - previous[0])
        iy = previous[1] + t * (center[1] - previous[1])

        ax, ay = self.start
        bx, by = self.end

        dx = bx - ax
        dy = by - ay

        u = ((ix - ax) * dx + (iy - ay) * dy) / (dx**2 + dy**2)

        if not 0 <= u <= 1:
            return None
        
        if previous_side < 0 and current_side > 0:
            direction = "negative_to_positive"
        else:
            direction = "positive_to_negative"

        if direction == self.entry_direction:
            event = "entered"
        else:
            event = "exited"

        event_key = (track_id, event)

        if event_key in self.counted_events:
            return None

        self.counted_events.add(event_key)
        
        if event == "entered":
            self.entered += 1
        else:
            self.exited += 1

        return event