"""Downloads must stay on the public internet, whatever address a page suggests."""

import asyncio
import socket

import httpx
import pytest

from research_agent.tools import network
from research_agent.tools.downloads import _download_one, download_pdfs
from research_agent.tools.network import PublicOnlyTransport, is_public
from research_agent.workspace import RunWorkspace, activate

PDF = b"%PDF-1.7 content"
PUBLIC, OTHER_PUBLIC, PUBLIC_V6 = "93.184.215.14", "8.8.8.8", "2606:4700::1111"


@pytest.mark.parametrize("address", [PUBLIC, PUBLIC_V6, "64:ff9b::808:808"])
def test_public_addresses_are_allowed(address):
    assert is_public(address)


@pytest.mark.parametrize(
    "address",
    ["127.0.0.1", "10.0.0.1", "172.16.0.1", "192.168.1.1", "169.254.169.254", "100.64.0.1",
     "0.0.0.0", "224.0.0.1", "255.255.255.255", "::1", "::", "fe80::1", "fd00::1",
     "::ffff:127.0.0.1", "2002:7f00:1::", "64:ff9b::7f00:1", "64:ff9b::c0a8:101"],
)
def test_everything_else_is_refused(address):
    assert not is_public(address)


@pytest.fixture
def net(monkeypatch):
    """A made-up internet: ``dns`` names, and ``serve`` answers what gets through."""

    class Net:
        dns = {}
        seen = []
        unreachable = set()

        def reply(self, request):
            return httpx.Response(200, content=PDF)

        def handle(self, request):
            self.seen.append(request)
            if request.url.host in self.unreachable:
                raise httpx.ConnectError("no route", request=request)
            return self.reply(request)

        def client(self):
            return httpx.AsyncClient(
                transport=PublicOnlyTransport(httpx.MockTransport(self.handle)),
                follow_redirects=True,
            )

    fake = Net()
    fake.dns, fake.seen, fake.unreachable = {}, [], set()

    async def addresses(host, port):
        if host not in fake.dns:
            raise socket.gaierror("unknown name")
        return fake.dns[host]

    monkeypatch.setattr(network, "_addresses", addresses)
    return fake


async def test_the_checked_address_is_the_one_connected_to(net, tmp_path):
    net.dns["papers.test"] = [PUBLIC]
    async with net.client() as client:
        status = await _download_one(client, "https://papers.test/a/x.pdf?v=2", tmp_path)
    assert status.startswith("saved")
    (request,) = net.seen
    assert str(request.url) == f"https://{PUBLIC}/a/x.pdf?v=2"
    # The site and its certificate are still identified by name.
    assert request.headers["host"] == "papers.test"
    assert request.extensions["sni_hostname"] == "papers.test"


@pytest.mark.parametrize("address", ["127.0.0.1", "192.168.1.1", "::1"])
async def test_a_name_pointing_inside_the_network_is_refused(net, tmp_path, address):
    net.dns["evil.test"] = [address]
    async with net.client() as client:
        status = await _download_one(client, "http://evil.test/x.pdf", tmp_path)
    assert status.startswith("failed") and "not a public internet address" in status
    assert net.seen == [] and list(tmp_path.iterdir()) == []


async def test_a_redirect_into_the_network_is_refused(net, tmp_path):
    net.dns |= {"papers.test": [PUBLIC], "router.test": ["192.168.1.1"]}
    net.reply = lambda request: httpx.Response(302, headers={"location": "http://router.test/"})
    async with net.client() as client:
        status = await _download_one(client, "https://papers.test/x.pdf", tmp_path)
    assert "not a public internet address" in status
    assert [r.url.host for r in net.seen] == [PUBLIC]


async def test_a_relative_redirect_keeps_the_site_name(net, tmp_path):
    net.dns["papers.test"] = [PUBLIC]
    net.reply = lambda request: (
        httpx.Response(200, content=PDF) if request.url.path == "/real.pdf"
        else httpx.Response(302, headers={"location": "/real.pdf"})
    )
    async with net.client() as client:
        assert (await _download_one(client, "https://papers.test/x", tmp_path)).startswith("saved")
    assert [r.headers["host"] for r in net.seen] == ["papers.test"] * 2


async def test_only_the_public_address_of_a_mixed_name_is_used(net, tmp_path):
    net.dns["mixed.test"] = ["127.0.0.1", PUBLIC]
    async with net.client() as client:
        await _download_one(client, "http://mixed.test/x.pdf", tmp_path)
    assert [r.url.host for r in net.seen] == [PUBLIC]


async def test_the_next_address_is_tried_when_one_does_not_connect(net, tmp_path):
    net.dns["papers.test"] = [PUBLIC, OTHER_PUBLIC]
    net.unreachable = {PUBLIC}
    async with net.client() as client:
        assert (await _download_one(client, "http://papers.test/x.pdf", tmp_path)).startswith("saved")
    net.unreachable = {PUBLIC, OTHER_PUBLIC}
    async with net.client() as client:
        assert (await _download_one(client, "http://papers.test/y.pdf", tmp_path)).startswith("failed")


async def test_an_unknown_name_is_reported_not_raised(net, tmp_path):
    async with net.client() as client:
        assert "cannot look up" in await _download_one(client, "http://nowhere.test/x.pdf", tmp_path)


async def test_the_tool_itself_cannot_reach_this_computer(tmp_path):
    """No stand-ins: a real server on this machine, asked for through the real tool."""
    hits = []

    async def serve(reader, writer):
        hits.append(await reader.readline())
        writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: %d\r\n\r\n%s" % (len(PDF), PDF))
        await writer.drain()
        writer.close()

    server = await asyncio.start_server(serve, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    async with server:
        with activate(RunWorkspace(tmp_path)):
            result = await download_pdfs.handler(
                {"urls": [f"http://127.0.0.1:{port}/a.pdf", f"http://localhost:{port}/b.pdf"]}
            )
    assert result["is_error"] and hits == []
    assert result["content"][0]["text"].count("not a public internet address") == 2
