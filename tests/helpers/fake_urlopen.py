"""A stand-in for the opening of an address in the standard library.

``urllib.request.urlopen`` and every opener built by hand end in the one method
``URLOPEN`` names. Tests that keep the network out patch it, never an engine
module's private fetch function::

    with patch(URLOPEN, side_effect=respond_with(text)) as network:
        ...
    network.assert_called_once()

A test that must see no fetch patches ``URLOPEN`` and asserts
``network.assert_not_called()`` after the call: the engine wraps whatever a
fetch raises, so a raising side effect alone could be swallowed.
"""

from __future__ import annotations

from typing import Any, Callable

URLOPEN = "urllib.request.OpenerDirector.open"


class FakeResponse:
    """The part of an HTTP response the engine's fetchers read."""

    status = 200

    def __init__(self, body: bytes) -> None:
        self._body = body

    def read(self, amt: int | None = None) -> bytes:
        """Return the body, cut to ``amt`` bytes when a size is asked."""
        if amt is None or amt < 0:
            return self._body
        return self._body[:amt]

    def __enter__(self) -> FakeResponse:
        """Enter the ``with`` block the fetchers open the response in."""
        return self

    def __exit__(self, *_exc: object) -> bool:
        """Leave the block; an exception inside it propagates."""
        return False


def respond_with(body: str | bytes) -> Callable[..., FakeResponse]:
    """Build a side effect for a patched ``urlopen`` that answers every request.

    Args:
        body: The response body; a ``str`` is encoded as UTF-8.

    Returns:
        A callable taking ``urlopen``'s arguments and returning a fresh response.
    """
    data = body.encode("utf-8") if isinstance(body, str) else body

    def _urlopen(*_args: Any, **_kwargs: Any) -> FakeResponse:
        return FakeResponse(data)

    return _urlopen


def requested_url(network: Any) -> str:
    """Return the URL of the last request a patched ``urlopen`` received.

    Args:
        network: The mock that replaced ``urlopen``.

    Returns:
        The full URL of that request.
    """
    request = network.call_args.args[0]
    return getattr(request, "full_url", request)
