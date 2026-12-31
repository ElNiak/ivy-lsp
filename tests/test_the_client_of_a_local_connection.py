"""What asks the Language Server is made for a server on this machine alone.

The health check and the HTTP client of a delegated call use no proxy. The client also
loads no web certificate and trusts no secure address. A client made for the web reads
the proxy variables and loads the certificates, and each delegated call would pay for
both.
"""

from __future__ import annotations

import asyncio
import datetime
import ipaddress
import ssl
import threading
from types import SimpleNamespace

import httpx
import pytest
from mcp.client.streamable_http import create_mcp_http_client
from mcp.server.fastmcp import FastMCP
from starlette.responses import JSONResponse, Response

from ivy_lsp.mcp.client import (
    HOST_QUALIFIES,
    LostInFlight,
    call_sidecar_once,
    check_sidecar_host,
)
from ivy_lsp.mcp.reply_connection import reply_reporting_client
from tests.helpers.http_host import served

pytestmark = pytest.mark.unit

_PROXIES = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY")


@pytest.fixture
def dead_proxy(monkeypatch):
    """The proxy variables name a closed port, and no variable exempts this machine."""
    for name in ("NO_PROXY", *_PROXIES):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.lower(), raising=False)
    for name in _PROXIES:
        monkeypatch.setenv(name, "http://127.0.0.1:9")
        monkeypatch.setenv(name.lower(), "http://127.0.0.1:9")


@pytest.mark.usefixtures("dead_proxy")
async def test_a_call_goes_past_a_dead_proxy():
    host = FastMCP("host")

    @host.tool()
    async def ivy_verify() -> str:
        return "done"

    async with served(host) as port:
        reply = await call_sidecar_once(port, "ivy_verify", {}, 10.0)

    assert reply is not None, "the call was not sent"
    assert reply.content[0].text == "done"


@pytest.mark.usefixtures("dead_proxy")
async def test_the_health_check_goes_past_a_dead_proxy():
    """A server that it does not find is sent no call at all."""
    host = FastMCP("host")

    @host.custom_route("/health", ["GET"])
    async def health(_request) -> JSONResponse:
        return JSONResponse({"workspace_root": "/ws"})

    async with served(host) as port:
        check = await check_sidecar_host(port, "/ws", quiet=True)

    assert check.verdict == HOST_QUALIFIES


async def test_making_the_client_loads_no_certificate(monkeypatch):
    loaded = []
    for name in ("load_verify_locations", "load_default_certs"):
        monkeypatch.setattr(
            ssl.SSLContext, name, lambda *_, name=name, **__: loaded.append(name)
        )
    await reply_reporting_client().aclose()

    assert loaded == []


def _certificate_of_this_machine(folder) -> str:
    """Write a certificate for 127.0.0.1, signed by itself, with its key.

    Returns:
        The path of the one file that holds both.
    """
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec

    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, "127.0.0.1")])
    address = x509.IPAddress(ipaddress.ip_address("127.0.0.1"))
    now = datetime.datetime.now(datetime.timezone.utc)
    certificate = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=1))
        .add_extension(x509.SubjectAlternativeName([address]), critical=False)
        .sign(key, hashes.SHA256())
    )
    path = folder / "host.pem"
    path.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
        + certificate.public_bytes(serialization.Encoding.PEM)
    )
    return str(path)


async def test_a_secure_address_is_refused(tmp_path):
    """The client checks a certificate, and holds none that could vouch for it."""
    secure = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    secure.load_cert_chain(_certificate_of_this_machine(tmp_path))

    async def answer(_reader, writer):
        writer.write(b"HTTP/1.1 200 OK\r\ncontent-length: 0\r\n\r\n")
        await writer.drain()
        writer.close()

    server = await asyncio.start_server(answer, "127.0.0.1", 0, ssl=secure)
    async with server, reply_reporting_client() as client:
        port = server.sockets[0].getsockname()[1]
        with pytest.raises(httpx.ConnectError, match="CERTIFICATE_VERIFY_FAILED"):
            await client.post(f"https://127.0.0.1:{port}/", json={"id": 1})


@pytest.mark.parametrize("given", [None, httpx.Timeout(3.0, read=7.0)])
async def test_the_timeouts_are_the_ones_given_or_the_sdks_own(given, monkeypatch):
    monkeypatch.delenv("SSLKEYLOGFILE", raising=False)
    async with (
        reply_reporting_client(timeout=given) as client,
        create_mcp_http_client(timeout=given) as sdks,
    ):
        assert client.timeout == sdks.timeout


async def test_the_client_keeps_what_it_is_given_and_follows_no_redirect():
    auth = httpx.BasicAuth("user", "word")
    async with reply_reporting_client(headers={"x-of": "call"}, auth=auth) as client:
        assert client.headers["x-of"] == "call"
        assert client.auth is auth
        assert client.follow_redirects is False


async def test_a_request_without_a_message_is_sent_too():
    """The SDK ends the session of a call with a DELETE, which carries none."""
    host = FastMCP("host")

    @host.custom_route("/session", ["DELETE"])
    async def end(_request) -> Response:
        return Response()

    async with served(host) as port, reply_reporting_client() as client:
        reply = await client.delete(f"http://127.0.0.1:{port}/session")
    assert reply.status_code == 200


@pytest.mark.parametrize("answered", [True, False])
async def test_the_session_is_ended_only_when_no_reply_is_awaited(answered):
    """From mcp 1.27 on, a server stops the calls of a session that ends."""
    host = FastMCP("host")
    go_on = threading.Event()
    asked = []

    @host.tool()
    async def ivy_verify() -> str:
        await asyncio.to_thread(go_on.wait, 10)
        return "done"

    def noting_each_request():
        app = host.streamable_http_app()

        async def answer(scope, receive, send):
            asked.append(scope.get("method"))
            await app(scope, receive, send)

        return answer

    if answered:
        go_on.set()
    noted = SimpleNamespace(streamable_http_app=noting_each_request)
    async with served(noted) as port:
        try:
            reply = await call_sidecar_once(
                port, "ivy_verify", {}, 10.0 * answered + 0.5
            )
        finally:
            go_on.set()

    assert isinstance(reply, LostInFlight) is not answered
    assert ("DELETE" in asked) is answered
