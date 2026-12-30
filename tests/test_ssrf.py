"""SSRF allowlist and redirect-hop tests for webfetch.fetch.ssrf."""

from __future__ import annotations

import socket
from unittest.mock import patch

import pytest
import requests

from webfetch.fetch.ssrf import (
    BlockedURLError,
    safe_get_public,
    validate_public_url,
)


def _fake_gai(host: str, port, *args, **kwargs):
    if host == "example.com":
        return [(socket.AF_INET, socket.SOCK_STREAM, 0, "", ("93.184.216.34", 0))]
    return [(socket.AF_INET, socket.SOCK_STREAM, 0, "", ("169.254.169.254", 0))]


@pytest.mark.parametrize(
    "bad_url",
    [
        "file:///etc/passwd",
        "http://127.0.0.1/",
        "http://0.0.0.0/",
        "http://100.64.0.1/",
        "http://169.254.169.254/latest/",
        "http://[::1]/",
        "http://[::ffff:127.0.0.1]/",
        "http://[64:ff9b::127.0.0.1]/",
        "http://[2002:7f00:0001::]/",
        "http://0177.0.0.1/",
        "http://2130706433/",
        "http://user@example.com/",
        "http://example.com\\@127.0.0.1/",
        "http://localhost/",
    ],
)
def test_blocks_non_public_and_ambiguous_urls(bad_url):
    with patch("socket.getaddrinfo", _fake_gai), pytest.raises(BlockedURLError):
        validate_public_url(bad_url)


def test_blocks_redirect_to_metadata():
    calls = []

    def fake_get(url, timeout, headers, allow_redirects):
        calls.append((url, allow_redirects))
        resp = requests.Response()
        resp.status_code = 302
        resp.headers["location"] = "http://169.254.169.254/latest/"
        return resp

    with (
        patch("socket.getaddrinfo", _fake_gai),
        patch("webfetch.fetch.ssrf.requests.get", side_effect=fake_get),
        pytest.raises(BlockedURLError),
    ):
        safe_get_public("https://example.com/start", timeout=5, headers={})
    assert calls == [("https://example.com/start", False)]


def test_allows_relative_public_redirect():
    seq = [
        (302, {"location": "/page"}, b""),
        (200, {}, b"hello"),
    ]

    def fake_get(url, timeout, headers, allow_redirects):
        status, hdrs, body = seq.pop(0)
        resp = requests.Response()
        resp.status_code = status
        resp.headers.update(hdrs)
        resp._content = body
        return resp

    with (
        patch("socket.getaddrinfo", _fake_gai),
        patch("webfetch.fetch.ssrf.requests.get", side_effect=fake_get),
    ):
        resp = safe_get_public("https://example.com/old", timeout=5, headers={})
    assert resp.status_code == 200 and resp.content == b"hello"
