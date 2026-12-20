"""Independent comparison of daily aircraft measurements.

Fit with equal total weight for the true aircraft and its selected rivals.
Only compare measured pairs. A missing report gives no score either way.
"""

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np
import polars as pl

from pia.history import Evidence
from pia.signatures import FIELDS, PERFORMANCE, STATUS, summarize

DailyReader = Callable[[set[str]], pl.DataFrame]


class ChangeScores(NamedTuple):
    """Compare the last measured days before a switch with the first ones after."""

    five_days: float
    ten_days: float
    equipment_agrees: bool

    def confirms(self, short: float = 1) -> bool:
        return self.equipment_agrees and self.five_days >= short and self.ten_days >= 1


_MEANS = (
    "nac_p",
    "nac_v",
    "sda",
    "n_grate",
    "n_brate",
    "n_nav_modes",
    "n_nav_heading_deg",
    "n_nav_qnh_hpa",
    "full100",
    "level",
    "p95_gs",
    "p95_alt",
)
_COLUMNS = [
    *(f"d_{c}" for c in FIELDS[1:]),
    *(f"r_{c}" for c in PERFORMANCE),
    *(f"m_{c}" for c in _MEANS),
    "smaller",
    "larger",
]


def _differences(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Order invariant. A given speed gap means more on a slower aircraft."""
    d = np.abs(x - y)
    j = len(STATUS) + 1
    ratio = d[:, j:] / np.maximum(0.1, np.abs(x[:, j:]) + np.abs(y[:, j:]))
    means = [FIELDS.index(c) for c in _MEANS]
    return np.column_stack(
        (
            d[:, 1:],
            ratio,
            (x[:, means] + y[:, means]) * 0.5,
            np.minimum(np.minimum(x[:, 0], y[:, 0]), 20),
            np.minimum(np.maximum(x[:, 0], y[:, 0]), 20),
        )
    )


class Measurements:
    def __init__(self, frame: pl.DataFrame):
        if (
            frame["icao"].null_count()
            or frame["icao"].n_unique() != len(frame)
            or frame["days"].null_count()
            or (frame["days"] < 1).any()
        ):
            raise ValueError("Expected one nonempty measurement per address")
        self.lookup = {code: i for i, code in enumerate(frame["icao"])}
        self.values = frame.select(FIELDS).to_numpy(order="c").astype(np.float32)

    def days(self, code: str) -> int:
        index = self.lookup.get(code)
        return int(self.values[index, 0]) if index is not None else 0

    def indices(self, pairs: Sequence[Evidence]):
        left = np.fromiter((self.lookup.get(e.pia, -1) for e in pairs), dtype=int)
        right = np.fromiter((self.lookup.get(e.real, -1) for e in pairs), dtype=int)
        return left, right, (left >= 0) & (right >= 0)

    def matrix(self, left: np.ndarray, right: np.ndarray):
        return _differences(self.values[left], self.values[right])

    def matches_performance(self, e: Evidence, *, confirmed: bool = False) -> bool:
        """Require equipment agreement and a distinctive flight envelope.

        For a light aircraft using mainly local routes, compare the spread
        of daily speeds as well as typical speed and height. An unusually
        fast light aircraft can instead supply strong evidence at the upper
        end of its range. Missing readings never count as agreement.
        """
        if e.pia not in self.lookup or e.real not in self.lookup:
            return False
        a, b = (self.values[self.lookup[i]] for i in (e.pia, e.real))

        def values(name):
            index = FIELDS.index(name)
            return float(a[index]), float(b[index])

        def close(name, limit):
            x, y = values(name)
            return abs(x - y) <= limit

        def similar(name):
            x, y = values(name)
            return min(x, y) > 0 and abs(x - y) <= 0.03 * min(x, y)

        if not (
            min(values("days")) >= 5
            and close("full100", 0.1)
            and close("nic_baro", 0.1)
            and close("sda", 0.1)
            and close("nac_v", 0.2)
            and close("nac_p", 0.5)
            and close("n_nav_qnh_hpa", 0.1)
            and close("n_nav_modes", 0.1)
            and similar("p95_gs_high")
        ):
            return False
        if min(values("p95_gs_high")) >= 330:
            return (
                close("p95_alt_high", 2000)
                and max(values("p95_alt_high")) <= 24000
                and close("nic", 0.3)
                and close("n_grate", 0.15)
                and close("n_brate", 0.15)
            )
        return (
            confirmed
            and e.shared_routes >= 2
            and e.shared_airports >= 3
            and min(values("p95_gs")) >= 130
            and close("p95_alt", 1000)
            and similar("p95_gs")
            and similar("p95_gs_low")
            and similar("peak_ground_speed_kt")
            and similar("peak_ground_speed_kt_high")
        )


class SignatureModel:
    def __init__(
        self, booster, measurements: Measurements, *, daily: DailyReader | None = None
    ):
        if booster.feature_name() != _COLUMNS or booster.num_model_per_iteration() != 1:
            raise ValueError("Incompatible PIA signature model")
        self.booster = booster
        self.measurements = measurements
        self.daily = daily
        self._reader = daily
        self._changes: dict[tuple[str, str], ChangeScores | None] = {}

    @classmethod
    def load(cls, path: Path, frame: pl.DataFrame, *, daily: DailyReader | None = None):
        import lightgbm as lgb

        return cls(lgb.Booster(model_file=str(path)), Measurements(frame), daily=daily)

    @staticmethod
    def fit(matrix: np.ndarray, labels: np.ndarray, weights: np.ndarray):
        import lightgbm as lgb

        if (
            matrix.shape != (len(labels), len(_COLUMNS))
            or weights.shape != labels.shape
            or set(np.unique(labels)) != {0, 1}
        ):
            raise ValueError("Expected measured pairs with at least one rival")
        params = {
            "objective": "binary",
            "learning_rate": 0.063,
            "max_bin": 64,
            "num_leaves": 14,
            "min_data_in_leaf": 60,
            "lambda_l2": 1.5,
            "lambda_l1": 0.1,
            "feature_fraction": 0.7,
            "min_gain_to_split": 0.08,
            "num_threads": 3,
            "verbosity": -1,
            "max_delta_step": 4,
            "deterministic": True,
            "force_col_wise": True,
            "seed": 99137,
        }
        data = lgb.Dataset(
            matrix, label=labels, weight=weights, feature_name=_COLUMNS, params=params
        )
        return lgb.train(params, data, num_boost_round=170)

    def scores(self, pairs: Sequence[Evidence]) -> np.ndarray:
        x, y, valid = self.measurements.indices(pairs)
        scores = np.zeros(len(pairs), dtype=float)
        usable = np.flatnonzero(valid)
        for start in range(0, len(usable), 50_000):
            j = usable[start : start + 50_000]
            matrix = self.measurements.matrix(x[j], y[j])
            scores[j] = self.booster.predict(matrix, raw_score=True, num_threads=3)
        return scores

    def score_without_days(
        self, pair: Evidence, omit: set[int], *, minimum_days: int
    ) -> float | None:
        """Rebuild both profiles after excluding entire UTC days since epoch."""
        if self.daily is None:
            return None
        codes = {pair.pia, pair.real}
        days = self.daily(codes).filter(
            ~pl.col("day").cast(pl.Int32).is_in(sorted(omit))
        )
        if days.is_empty():
            return None
        measured = Measurements(summarize(days))
        if any(measured.days(code) < minimum_days for code in codes):
            return None
        return float(SignatureModel(self.booster, measured).scores([pair])[0])

    def change_scores(
        self, pairs: Sequence[Evidence]
    ) -> dict[tuple[str, str], ChangeScores]:
        """A comparison across one change, independent of distant equipment.

        Reports outside the flight records can contradict a clean change.
        Reject overlapping days, long unobserved intervals and missing data.
        A reader represents a fixed snapshot. Remember missing measurements
        too, so each policy sweep can reuse the same daily partitions.
        """
        if not pairs or self.daily is None:
            return {}
        if self._reader is not self.daily:
            self._changes.clear()
            self._reader = self.daily
        requested = {(e.pia, e.real) for e in pairs}
        missing = requested - self._changes.keys()
        if missing:
            codes = {code for pair in missing for code in pair}
            found = self._compare_days(self.daily(codes), missing)
            self._changes.update((pair, found.get(pair)) for pair in missing)
        return {
            pair: scores
            for pair in requested
            if (scores := self._changes[pair]) is not None
        }

    def _compare_days(
        self, days: pl.DataFrame, pairs: set[tuple[str, str]]
    ) -> dict[tuple[str, str], ChangeScores]:
        days = days.sort("icao", "day")
        bounds = {
            i: (first, last)
            for i, first, last, count in days.group_by("icao")
            .agg(
                pl.col("day").min().alias("first"),
                pl.col("day").max().alias("last"),
                pl.len(),
            )
            .iter_rows()
            if count >= 5
        }
        order = {}
        for pia, real in sorted(pairs):
            if pia not in bounds or real not in bounds:
                continue
            a, b = sorted((pia, real), key=bounds.get)
            if 0 < (bounds[b][0] - bounds[a][1]).days <= 30:
                order[pia, real] = a, b
        if not order:
            return {}

        def window(n):
            groups = days.group_by("icao")
            before = Measurements(summarize(groups.tail(n)))
            after = Measurements(summarize(groups.head(n)))
            x = before.values[[before.lookup[a] for a, _ in order.values()]]
            y = after.values[[after.lookup[b] for _, b in order.values()]]
            values = self.booster.predict(
                _differences(x, y), raw_score=True, num_threads=3
            )
            return values, np.abs(x - y)

        five, _ = window(5)
        ten, differences = window(10)
        # Require agreement on directly observed settings as well as scores.
        agree = np.ones(len(order), dtype=bool)
        for name in (
            "nac_p",
            "nac_v",
            "nic_baro",
            "sda",
            "n_nav_modes",
            "n_nav_qnh_hpa",
        ):
            limit = 0.25 if name in ("nac_p", "nac_v") else 0.1
            agree &= differences[:, FIELDS.index(name)] <= limit
        return {
            pair: ChangeScores(float(s), float(t), bool(ok))
            for pair, s, t, ok in zip(order, five, ten, agree, strict=True)
        }
