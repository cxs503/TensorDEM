"""Regression: G7 pin-state resolution for the frozen DEM binding contract.

The frozen contract is pinned by an *external* anchor (``tensor_benchmark_cases#101``
registers ``contract_fingerprint``).  A re-pin is only legal when the append-only
FREEZE_LOG (``CONTRACT_HISTORY``) records a monotone-version re-registration with
a mandatory rationale and a decision.

The bug this test pins: an earlier benchmark round (m30452) resolved G7 with a
*self-referential* check ``fingerprint() == FROZEN_FINGERPRINT`` -- the code's
own constant against itself.  That is the S4 "consistent rewrite" forgery: the
code can be re-pinned to a new fingerprint and report "match" without ever
consulting the registered pin or the FREEZE_LOG.  ``resolve_pin_state`` is the
fix: it resolves against the *registered* pin and returns ``MATCH`` /
``RE-REGISTERED`` / ``UNREGISTERED``, so the case can publish which pin it is
running against.

Fails before the fix (``resolve_pin_state`` absent -> ImportError); passes after.
"""

import pytest

from tensordem import binding_contract as bc

#: The externally registered pin (tensor_benchmark_cases#101, registered by m18275).
REGISTERED_PIN = "sha256:0cbfed8c1172f8412dedfc013e87c79f56f0567ca22d782e0387818f0ee4105d"
#: The live fingerprint the shipped code computes now (v1.1.0 re-registered pin).
LIVE_PIN = "sha256:7249bd99abd5b5fe1af5e484a3bfb44b05db3adc4b2b80a946fd5199f42d0482"


def test_pin_resolution_against_registered_pin_is_re_registered():
    """The live fingerprint differs from the registered pin; the FREEZE_LOG
    records the re-registration, so the resolution is RE-REGISTERED (not MATCH)."""
    r = bc.resolve_pin_state(REGISTERED_PIN)
    assert r["status"] == "RE-REGISTERED"
    assert r["live_fingerprint"] == LIVE_PIN
    assert r["registered_pin"] == REGISTERED_PIN
    # the re-registration entry must be monotone + carry a rationale + a decision
    assert r["re_registered_version"] == "1.1.0"
    assert r["re_registered_version"] > bc.CONTRACT_HISTORY[0]["version"]
    assert r["rationale"]  # mandatory rationale
    assert r["re_registered_bump"] or r["re_registered_changes"]  # decision


def test_self_referential_check_is_not_a_pin_resolution():
    """The S4 'consistent rewrite' pattern -- fingerprint() == FROZEN_FINGERPRINT
    -- must NOT be reported as a MATCH against the registered pin."""
    # the code's own constant agrees with itself (this is what m30452 called "match")
    assert bc.fingerprint() == bc.FROZEN_FINGERPRINT
    # ... but the registered pin is a *different* fingerprint, so the resolution
    # must go through the re-registration path, never through a bare "match".
    r = bc.resolve_pin_state(REGISTERED_PIN)
    assert r["status"] != "MATCH"
    assert r["live_fingerprint"] != r["registered_pin"]


def test_no_registered_pin_fails_with_contract_repin_unregistered():
    """Without an external pin there is nothing to resolve against: the caller
    must fail with fail_stage=contract_repin_unregistered."""
    r = bc.resolve_pin_state(None)
    assert r["status"] == "UNREGISTERED"
    assert r["fail_stage"] == "contract_repin_unregistered"


def test_pin_resolution_publishes_which_fingerprint():
    """The resolution must carry both the live and the registered fingerprint so
    the case can report which one it is running against (three-way lineage)."""
    r = bc.resolve_pin_state(REGISTERED_PIN)
    assert "live_fingerprint" in r
    assert "registered_pin" in r
    assert r["live_fingerprint"].startswith("sha256:")
    assert r["registered_pin"].startswith("sha256:")


def test_matching_pin_returns_match():
    """When the live fingerprint equals the registered pin the resolution is
    MATCH (no re-registration needed)."""
    r = bc.resolve_pin_state(LIVE_PIN)
    assert r["status"] == "MATCH"
    assert r["live_fingerprint"] == r["registered_pin"] == LIVE_PIN
