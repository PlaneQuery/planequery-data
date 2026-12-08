"""Provider days that must not be used to build complete flight outputs."""

from datetime import date


ADSBLOL_SKIP_DAYS = {
    # Published split tar has an invalid header; both parts match GitHub SHA-256 digests.
    # https://github.com/adsblol/globe_history_2025/releases/tag/v2025.10.15-planes-readsb-prod-0
    date(2025, 10, 15),
    # Published split tar is malformed; both parts match GitHub SHA-256 digests.
    # https://github.com/adsblol/globe_history_2026/releases/tag/v2026.04.30-planes-readsb-prod-0
    date(2026, 4, 30),
    # Published split tar is malformed; both parts match GitHub SHA-256 digests.
    # https://github.com/adsblol/globe_history_2026/releases/tag/v2026.05.04-planes-readsb-prod-0
    date(2026, 5, 4),
    date(2026, 5, 5),
    date(2026, 5, 6),
}
