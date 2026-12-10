"""
Transport-independent interfaces between the server logic and the clients.

The server reaches every client through a ClientProxy, whatever the client is (an object in the same process,
a process on the other side of a TCP connection, ...). A ServerTransport connects the clients and returns their
proxies; on the client side, a transport receives the requests and answers them with handle_request.
Adding a protocol means implementing these pieces: FederatedServer and FederatedClient do not change.
"""
from abc import ABC, abstractmethod
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from typing import Callable

from ..messages import ClientReport, ClientUpdate, FinalModel, GlobalModel


class ClientUnavailable(ConnectionError):
    """A client cannot be reached anymore (connection closed or lost)."""


class ClientProxy(ABC):
    """The server's view of one client."""

    # payload bytes exchanged with the client (None when nothing is transmitted, e.g. in the same process)
    bytes_sent: int | None = None
    bytes_received: int | None = None

    @abstractmethod
    def fit(self, request: GlobalModel) -> ClientUpdate:
        """Send a global model and wait for the client's update."""

    @abstractmethod
    def finish(self, request: FinalModel) -> ClientReport:
        """Send the final model and wait for the client's report."""


class ServerTransport(ABC):
    """Connects the server to its clients."""

    name: str  # stored in the run config.json

    @abstractmethod
    def connect(self, number_clients: int) -> list[ClientProxy]:
        """Wait until `number_clients` clients are reachable and return their proxies."""

    def call_all(self, clients: list[ClientProxy], call: Callable[[ClientProxy], object]) -> list:
        """
        Apply `call` to every client and return the results in the order of `clients`. Default: concurrently,
        as remote clients work in parallel and each call mostly waits for its client. The first failure is raised
        at once, without waiting for the other clients: the calls still running end when close() releases the
        connections.
        """
        pool = ThreadPoolExecutor(max_workers=max(1, len(clients)))
        try:
            futures = [pool.submit(call, client) for client in clients]
            wait(futures, return_when=FIRST_EXCEPTION)
            return [future.result() for future in futures]  # raises the first failure, if any
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    def close(self) -> None:
        """Release the resources of the connections."""


def handle_request(client, request: GlobalModel | FinalModel) -> ClientUpdate | ClientReport:
    """Client side of every transport: answer a request of the server with the client's method."""
    match request:
        case GlobalModel():
            return client.fit(request)
        case FinalModel():
            return client.finish(request)
    raise TypeError(f"Unexpected request from the server: {type(request).__name__}")
