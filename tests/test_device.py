"""Device selection: exclusions by index and PCI bus, scoring, and the CPU fallback."""

from __future__ import annotations

import pytest

from sightline import device


def test_exclusions_by_index_and_pci_bus() -> None:
    exclusion = device.excluded(" 1, pci:3b ,pci:0x5e,")
    assert exclusion.indices == frozenset({1})
    assert exclusion.buses == frozenset({0x3B, 0x5E})
    assert {"index": 1, "bus": 0x63} in exclusion
    assert {"index": 0, "bus": 0x5E} in exclusion
    assert {"index": 0, "bus": 0x63} not in exclusion
    assert device.excluded("") == device.Exclusion()


def test_load_reports_utilisation_by_bus() -> None:
    for bus, busy in device.load().items():
        assert bus >= 0 and 0.0 <= busy <= 100.0


def test_a_pci_address_is_read_with_or_without_a_domain() -> None:
    # AMD sysfs and nvidia-smi disagree on the domain: parse both, or every NVIDIA card
    # reads as idle (one ValueError used to discard the whole table).
    assert device._bus_of("0000:43:00.0") == 0x43
    assert device._bus_of("00000000:0B:00.0") == 0x0B
    assert device._bus_of("46:00.0") == 0x46
    with pytest.raises(ValueError):
        device._bus_of("gpu0")
