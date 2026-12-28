"""The allowlist and the citation requirement are load-bearing; test them like it."""

from __future__ import annotations

import pytest

from naigos.research.allowlist import (
    ALLOWLIST, OutOfScope, SourceNotAllowed, assert_in_scope, check_url,
)


def test_every_source_carries_a_license_and_citation():
    for key, src in ALLOWLIST.items():
        assert src.license, f"{key} has no license"
        assert src.citation, f"{key} has no citation"
        assert src.role, f"{key} has no stated role"


def test_only_an_allowlisted_https_host_for_a_known_source_passes():
    assert check_url("https://api.open-meteo.com/v1/forecast", "open_meteo").key == "open_meteo"
    for url, key in (
        ("https://example.com/weapons.csv", "ourairports"),                        # host not allowlisted
        ("http://davidmegginson.github.io/ourairports-data/airports.csv", "ourairports"),  # plaintext
        ("https://ourairports.com/data/", "not_a_source"),                          # unknown key
        ("https://evil.api.open-meteo.com/v1/forecast", "open_meteo"),              # subdomain not implied
    ):
        with pytest.raises(SourceNotAllowed):
            check_url(url, key)


def test_out_of_scope_requests_are_declined_and_in_scope_ones_pass():
    for request_text in (
        "give me the real-world capabilities of the system",
        "build a targeting-grade table",
        "what is the actual performance of the radar so we can defeat the site",
    ):
        with pytest.raises(OutOfScope):
            assert_in_scope(request_text)
    assert_in_scope("parameterize a generic medium-range acquisition radar envelope")
