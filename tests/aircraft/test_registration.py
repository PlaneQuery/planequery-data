import polars as pl
import pytest

from aircraft.registration import (
    is_valid_n_number,
    is_valid_n_number_expr,
    is_valid_registration_callsign,
    is_valid_registration_callsign_expr,
    n_number_to_icao,
)


@pytest.mark.parametrize(
    "value",
    ["N1", "N12345", "N1A", "N1234Z", "N1AA", "N123AZ", " n123ab "],
)
def test_valid_n_numbers(value):
    assert is_valid_n_number(value)


@pytest.mark.parametrize(
    "value",
    [None, "", "N0", "N0123", "N123456", "N1234AB", "N123I", "N123O", "NKS108"],
)
def test_invalid_n_numbers(value):
    assert not is_valid_n_number(value)


def test_n_number_polars_expression_normalizes_values():
    result = pl.DataFrame(
        {"registration": ["n123ab", " N123 ", "N1234AB", None]}
    ).select(is_valid_n_number_expr("registration").alias("valid"))

    assert result.get_column("valid").to_list() == [True, True, False, False]


@pytest.mark.parametrize("value", ["N123AB", "C-GABC", "G-ABCD", "ec-abc"])
def test_valid_registration_callsigns(value):
    assert is_valid_registration_callsign(value)


@pytest.mark.parametrize("value", [None, "NKS108", "N123A4", "CGABC", "-ABC"])
def test_invalid_registration_callsigns(value):
    assert not is_valid_registration_callsign(value)


def test_registration_callsign_polars_expression():
    result = pl.DataFrame({"callsign": ["N123AB", " c-gabc ", "NKS108", None]}).select(
        is_valid_registration_callsign_expr("callsign").alias("valid")
    )

    assert result.get_column("valid").to_list() == [True, True, False, False]


@pytest.mark.parametrize(
    ("registration", "icao"),
    [
        ("N1", "a00001"),
        ("N1A", "a00002"),
        ("N1AA", "a00003"),
        ("N1AZ", "a0001a"),
        ("N1B", "a0001b"),
        ("N1ZZ", "a00259"),
        ("N10", "a0025a"),
        ("N99999", "adf7c7"),
        (" n123ab ", "a05ed9"),
        ("N52202", "a692cf"),
        ("N941KD", "ad11c4"),
        ("N6JR", "a7c365"),
        ("N60LD", "a7c5e4"),
        ("N16DJ", "a0efa9"),
    ],
)
def test_n_number_allocation_boundaries_and_local_faa_examples(registration, icao):
    assert n_number_to_icao(registration) == icao


@pytest.mark.parametrize(
    "value",
    [None, "", "N0", "N0123", "N123456", "N1234AB", "N123I", "N123O", "NKS108"],
)
def test_invalid_registration_has_no_computed_allocation(value):
    assert n_number_to_icao(value) is None


def test_every_allocated_address_round_trips_through_independent_name_enumeration():
    # Enumerate the namespace without the implementation's numeric strides.
    # For each numeric prefix: the bare prefix, letter endings in prefix order,
    # and then its numeric children. This is the published allocation order.
    letters = "ABCDEFGHJKLMNPQRSTUVWXYZ"

    def names(prefix):
        yield prefix
        if len(prefix) < 6:
            for first in letters:
                yield prefix + first
                if len(prefix) < 5:
                    for second in letters:
                        yield prefix + first + second
            for digit in "0123456789":
                yield from names(prefix + digit)

    address = 0xA00001
    for first in "123456789":
        for registration in names("N" + first):
            assert n_number_to_icao(registration) == f"{address:06x}"
            address += 1
    assert address == 0xADF7C8
    assert address - 0xA00001 == 915399
