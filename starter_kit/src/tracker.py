from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable
import numpy as np

from .data import Detection
from .kalman import KalmanCV

from scipy.optimize import linear_sum_assignment

@dataclass(frozen=True)
class TrackView:
    """Состояние трека для счётчика, записи CSV и визуализации.

    bbox — (x, y, width, height), center — (cx, cy), координаты в пикселях.
    source — "measurement" или "prediction"; confirmed — подтверждён ли трек.
    missed — число последовательных пропусков; recovered — вернулось ли
    измерение после пропуска именно в текущем кадре.
    """

    track_id: int
    bbox: tuple[float, float, float, float]
    center: tuple[float, float]
    source: str
    confirmed: bool
    missed: int
    recovered: bool = False

@dataclass
class Track:
    track_id: int
    kf: KalmanCV
    width: float
    height: float
    hits: int = 1
    missed: int = 0
    source: str = "measurement"
    confirmed: bool = False
    recovered: bool = False


class MultiObjectTracker:
    """Сопровождать объекты по центрам обнаружений.

    Параметры
    ----------
    min_hits : int
        Число успешных наблюдений для подтверждения трека, включая первое.
    max_missed : int
        Допустимое число последовательных кадров без измерения.
        Удаляйте трек, когда missed становится больше max_missed.
    max_distance : float
        Максимальное расстояние между прогнозом и измерением в пикселях.
    process_var, measurement_var : float
        Параметры фильтра Калмана.
    """

    def __init__(
        self,
        min_hits: int = 3,
        max_missed: int = 15,
        max_distance: float = 80.0,
        process_var: float = 25.0,
        measurement_var: float = 36.0,
    ) -> None:
        # TODO(student): проверьте и сохраните параметры, создайте треки и счётчик ID.
        self.min_hits = min_hits
        self.max_missed = max_missed
        self.max_distance = max_distance
        self.process_var = process_var
        self.measurement_var = measurement_var

        self.tracks: list[Track] = []
        self.next_id = 1

        if min_hits < 1:
            raise ValueError("min_hits must be >= 1")
        if max_missed < 0:
            raise ValueError("max_missed must be >= 1")
        if max_distance <= 0:
            raise ValueError("max_distance must be >= 1")
        if process_var < 1:
            raise ValueError("process_var must be >= 1")
        if measurement_var <= 0:
            raise ValueError("measurement_var must be >= 1")


    def step(self, detections: Iterable[Detection], dt: float = 1.0) -> list[TrackView]:
        """Обработать один кадр и вернуть все активные треки, включая прогнозы.

        detections — обнаружения текущего кадра; пустой список означает пропуск.
        dt — число кадров с прошлого шага. Каждое измерение сопоставляется
        не более чем одному треку. ID удалённых треков не используйте повторно.
        """
        detections = list(detections)
        cost_matrix = np.zeros((len(self.tracks), len(detections)))

        for track in self.tracks:
            track.kf.predict(dt)

        n_tracks = len(self.tracks)
        n_detections = len(detections)

        for i, track in enumerate(self.tracks):
            for j, detection in enumerate(detections):
                distance = np.linalg.norm(track.kf.center - np.array(detection.center))

                cost_matrix[i, j] = distance

        matched_tracks = set()
        matched_detections = set()

        if n_tracks > 0 and n_detections > 0:
            gated_cost = cost_matrix.copy()
            gated_cost[gated_cost > self.max_distance] = 1e9

            row_ind, col_ind = linear_sum_assignment(gated_cost)

            for i, j in zip(row_ind, col_ind):
                if cost_matrix[i, j] <= self.max_distance:
                    matched_tracks.add(i)
                    matched_detections.add(j)

                    track = self.tracks[i]
                    detection = detections[j]

                    track.kf.update(detection.center)

                    track.width = detection.width
                    track.height = detection.height
                    track.recovered = track.missed > 0
                    track.missed = 0
                    track.hits += 1
                    track.source = "measurement"
                    track.confirmed = track.hits >= self.min_hits

        for i, track in enumerate(self.tracks):
            if i not in matched_tracks:
                track.missed += 1
                track.source = "prediction"
                track.recovered = False

        self.tracks = [track for track in self.tracks if track.missed <= self.max_missed]

        for j, detection in enumerate(detections):
            if j not in matched_detections:

                kf = KalmanCV(
                    center=detection.center,
                    process_var=self.process_var,
                    measurement_var=self.measurement_var
                )

                track = Track(
                    track_id=self.next_id,
                    kf=kf,
                    width=detection.width,
                    height=detection.height,
                    confirmed=self.min_hits == 1
                )

                self.tracks.append(track)
                self.next_id += 1
        views = []

        for track in self.tracks:
            cx, cy = map(float, track.kf.center)

            bbox = (
                cx - track.width / 2,
                cy - track.height / 2,
                track.width,
                track.height
            )

            views.append(
                TrackView(
                    track_id=track.track_id,
                    bbox=bbox,
                    center=(cx, cy),
                    source=track.source,
                    confirmed=track.confirmed,
                    missed=track.missed,
                    recovered=track.recovered
                )
            )

        return views