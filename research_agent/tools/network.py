"""Keeping downloads on the public internet.

The URLs handed to ``download_pdfs`` come from a model that has been reading untrusted web
pages, and this machine can reach things those pages cannot: its own services, the router,
everything else on the local network. So a download may only connect to a public address.
"""

import asyncio
import ipaddress
import socket

import httpx

# IPv4 addresses wrapped in IPv6 for networks without IPv4. Python counts the whole range
# as public, whatever is wrapped inside, so 127.0.0.1 would pass through it.
_NAT64 = ipaddress.ip_network("64:ff9b::/96")


def is_public(address: str) -> bool:
    """Whether ``address`` is an ordinary public internet address."""
    ip = ipaddress.ip_address(address)
    if ip.version == 6 and ip in _NAT64:
        ip = ipaddress.ip_address(int(ip) & 0xFFFFFFFF)
    return ip.is_global and not ip.is_multicast


async def _addresses(host: str, port: int) -> list[str]:
    """Every address ``host`` resolves to, IPv4 first because it is the likelier to work."""
    infos = await asyncio.get_running_loop().getaddrinfo(host, port, type=socket.SOCK_STREAM)
    infos.sort(key=lambda info: info[0] != socket.AF_INET)
    return list(dict.fromkeys(info[4][0] for info in infos))


class PublicOnlyTransport(httpx.AsyncBaseTransport):
    """Connects to public addresses only.

    httpx calls the transport once per hop, so a redirect is checked like any other
    request. The connection goes to the very address that was checked: checking a name and
    then letting the library look it up again would let the answer change in between.
    """

    def __init__(self, inner: httpx.AsyncBaseTransport | None = None) -> None:
        # Connections are pooled by address, and one address can serve many hosts, so a
        # reused connection could carry one host's certificate and another host's request.
        self._inner = inner or httpx.AsyncHTTPTransport(
            limits=httpx.Limits(max_keepalive_connections=0)
        )

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        host = request.url.host
        port = request.url.port or (443 if request.url.scheme == "https" else 80)
        try:
            found = await _addresses(host, port)
        except OSError as exc:
            raise httpx.ConnectError(f"cannot look up {host}: {exc}", request=request) from exc

        allowed = [address for address in found if is_public(address)]
        if not allowed:
            raise httpx.ConnectError(
                f"{host} is not a public internet address", request=request
            )

        for address in allowed:
            # A copy: httpx resolves relative redirects against the original request's URL.
            # The Host header is already set on it, and the certificate is still checked
            # against the name rather than the address.
            pinned = httpx.Request(
                request.method,
                request.url.copy_with(host=address),
                headers=request.headers,
                stream=request.stream,
                extensions={**request.extensions, "sni_hostname": host},
            )
            try:
                return await self._inner.handle_async_request(pinned)
            except (httpx.ConnectError, httpx.ConnectTimeout):
                if address == allowed[-1]:
                    raise
        raise AssertionError("unreachable: the last address returns or raises")

    async def aclose(self) -> None:
        await self._inner.aclose()
