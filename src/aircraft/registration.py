import re

import polars as pl

_N_NUMBER_BODY = (
    r"N(?:[1-9][0-9]{0,4}|"
    r"[1-9][0-9]{0,3}[A-HJ-NP-Z]|"
    r"[1-9][0-9]{0,2}[A-HJ-NP-Z]{2})"
)
N_NUMBER_PATTERN = rf"^{_N_NUMBER_BODY}$"

_HYPHENATED_REGISTRATION_BODY = r"[A-Z]{1,3}-[A-Z0-9]{2,5}"
REGISTRATION_CALLSIGN_PATTERN = (
    rf"^(?:{_HYPHENATED_REGISTRATION_BODY}|{_N_NUMBER_BODY})$"
)

_N_NUMBER_RE = re.compile(N_NUMBER_PATTERN)
_REGISTRATION_CALLSIGN_RE = re.compile(REGISTRATION_CALLSIGN_PATTERN)
_N_NUMBER_LETTERS = "ABCDEFGHJKLMNPQRSTUVWXYZ"


def is_valid_n_number(value: str | None) -> bool:
    """Return whether a value is a valid, normalized FAA N-number."""
    if value is None:
        return False
    return _N_NUMBER_RE.fullmatch(value.strip().upper()) is not None


def n_number_to_icao(value: str | None) -> str | None:
    """Compute the ordinary US 24-bit allocation for a valid FAA N-number.

    Return lowercase six-digit hex, or ``None`` for an invalid N-number. This
    arithmetic identifies an allocation. It cannot establish registration
    status, verify a transmitted callsign or decode a PIA address.

    See tar1090's ``n_reg`` inverse allocation in
    https://github.com/wiedehopf/tar1090/blob/master/html/registrations.js
    Numeric-prefix blocks contain 601 possible zero-to-two-letter endings and
    four-digit prefixes contain 25 zero-to-one-letter endings before digits.
    """
    if not is_valid_n_number(value):
        return None
    body = value.strip().upper()[1:]
    digit_count = next(
        (index for index, character in enumerate(body) if not character.isdigit()),
        len(body),
    )
    digits, letters = body[:digit_count], body[digit_count:]
    offset = (int(digits[0]) - 1) * 101711
    for digit, block_size, endings in zip(
        digits[1:], (10111, 951, 35, 1), (601, 601, 601, 25)
    ):
        offset += endings + int(digit) * block_size
    if letters:
        offset += 1 + _N_NUMBER_LETTERS.index(letters[0]) * (
            25 if digit_count < 4 else 1
        )
        if len(letters) == 2:
            offset += 1 + _N_NUMBER_LETTERS.index(letters[1])
    return f"{0xA00001 + offset:06x}"


def is_valid_n_number_expr(column: str) -> pl.Expr:
    """Return a Polars expression validating FAA N-numbers in ``column``."""
    return (
        pl.col(column)
        .str.strip_chars()
        .str.to_uppercase()
        .str.contains(N_NUMBER_PATTERN)
        .fill_null(False)
    )


def is_valid_registration_callsign(value: str | None) -> bool:
    """Validate an N-number or a hyphenated international registration."""
    if value is None:
        return False
    return _REGISTRATION_CALLSIGN_RE.fullmatch(value.strip().upper()) is not None


def is_valid_registration_callsign_expr(column: str) -> pl.Expr:
    """Return a Polars expression validating registration-like callsigns."""
    return (
        pl.col(column)
        .str.strip_chars()
        .str.to_uppercase()
        .str.contains(REGISTRATION_CALLSIGN_PATTERN)
        .fill_null(False)
    )
