"""
TCP transport: the server listens, every client connects and answers the server's requests.

Each message is framed as 4 bytes with the payload length (big endian) followed by the payload, the message
encoded by a codec (pickle by default).
"""
import logging
import socket
import struct
import time

from ..messages import ClientReport, ClientUpdate, FinalModel, GlobalModel
from .codec import PickleCodec
from .base import ClientProxy, ClientUnavailable, ServerTransport, handle_request

logger = logging.getLogger(__name__)

_LENGTH = struct.Struct('!I')


def send_frame(sock: socket.socket, payload: bytes) -> None:
    sock.sendall(_LENGTH.pack(len(payload)) + payload)


def _receive_exactly(sock: socket.socket, n_bytes: int) -> bytearray | None:
    """Read exactly n_bytes (recv may return fewer); None if the peer closed the connection before any byte."""
    buffer = bytearray(n_bytes)
    view = memoryview(buffer)
    received = 0
    while received < n_bytes:
        n = sock.recv_into(view[received:])
        if n == 0:
            if received == 0:
                return None
            raise ConnectionError(f"Connection closed after {received} of {n_bytes} bytes")
        received += n
    return buffer


def receive_frame(sock: socket.socket) -> bytes | None:
    """
    The next payload, or None if the peer closed the connection between two messages.
    Raises ConnectionError if it closed in the middle of a message.
    """
    header = _receive_exactly(sock, _LENGTH.size)
    if header is None:
        return None
    (length,) = _LENGTH.unpack(header)
    payload = _receive_exactly(sock, length) if length else bytearray()
    if payload is None:
        raise ConnectionError("Connection closed before the message payload")
    return bytes(payload)


class TcpClientProxy(ClientProxy):
    """A client connected to the server: each request is a message, each reply the next message received."""

    def __init__(self, sock: socket.socket, address, codec):
        self._socket = sock
        self.address = address
        self._codec = codec
        self.bytes_sent = 0
        self.bytes_received = 0

    def fit(self, request: GlobalModel) -> ClientUpdate:
        return self._call(request, ClientUpdate)

    def finish(self, request: FinalModel) -> ClientReport:
        return self._call(request, ClientReport)

    def _call(self, request, reply_type: type):
        payload = self._codec.encode(request)
        try:
            send_frame(self._socket, payload)
            reply = receive_frame(self._socket)
        except OSError as e:
            raise ClientUnavailable(f"Client {self.address}: {e}") from e
        if reply is None:
            raise ClientUnavailable(f"Client {self.address} closed the connection")
        self.bytes_sent += len(payload)
        self.bytes_received += len(reply)
        message = self._codec.decode(reply)
        if not isinstance(message, reply_type):
            raise TypeError(f"Client {self.address} answered {type(message).__name__}, "
                            f"expected {reply_type.__name__}")
        return message

    def close(self) -> None:
        # shutdown first: it also wakes up a thread still blocked in recv on this socket
        try:
            self._socket.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass  # already disconnected
        self._socket.close()


def _enable_keepalive(sock: socket.socket, idle: int = 60, interval: int = 10, count: int = 6) -> None:
    """
    TCP keepalive: a peer whose host disappears without closing the connection (network lost, machine off) is
    detected after about idle + interval * count seconds, and the pending recv fails instead of waiting forever.
    """
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
    for option, value in (('TCP_KEEPIDLE', idle), ('TCP_KEEPINTVL', interval), ('TCP_KEEPCNT', count)):
        if hasattr(socket, option):  # not available on every platform
            sock.setsockopt(socket.IPPROTO_TCP, getattr(socket, option), value)


class TcpServerTransport(ServerTransport):
    """
    Listens on `address` and waits for the clients to connect.

    A client whose host disappears is detected by TCP keepalive. A client that is alive but stops answering
    (hung, suspended) is detected only with `reply_timeout`: the seconds the server waits for each reply, which
    must be longer than the slowest local update of a round. None (default) waits without limit.
    """
    name = 'tcp'

    def __init__(self, address: tuple, codec=PickleCodec, reply_timeout: float | None = None):
        self.address = address
        self._codec = codec
        self.reply_timeout = reply_timeout
        self._socket = None
        self._clients: list[TcpClientProxy] = []

    def connect(self, number_clients: int) -> list[ClientProxy]:
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)  # quick restart on the same port
        listener.bind(self.address)
        listener.listen(number_clients)
        self._socket = listener  # assigned after listen(): `port` is set only when clients can connect
        logger.info("Listening on %s:%d, waiting for %d clients", *self._socket.getsockname()[:2], number_clients)
        while len(self._clients) < number_clients:
            client_socket, client_address = self._socket.accept()
            client_socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            _enable_keepalive(client_socket)
            client_socket.settimeout(self.reply_timeout)
            self._clients.append(TcpClientProxy(client_socket, client_address, self._codec))
            logger.info("Client connected: %s (%d/%d)", client_address, len(self._clients), number_clients)
        return list(self._clients)

    @property
    def port(self) -> int | None:
        """Port the server listens on (useful with port 0, chosen by the system), None until it accepts connections."""
        return self._socket.getsockname()[1] if self._socket is not None else None

    def close(self) -> None:
        for client in self._clients:
            client.close()
        if self._socket is not None:
            self._socket.close()


class TcpClientTransport:
    """Connects a client to the server and answers its requests until the final model."""

    def __init__(self, server_address: tuple, codec=PickleCodec, connect_retries: int = 10,
                 retry_delay: float = 1.0):
        self.server_address = server_address
        self._codec = codec
        self._connect_retries = connect_retries
        self._retry_delay = retry_delay

    def run(self, client) -> None:
        # data and model are ready before connecting: the server's rounds do not wait for them
        client.prepare()
        sock = self._connect()
        try:
            while True:
                payload = receive_frame(sock)
                if payload is None:
                    logger.info("The server closed the connection")
                    return
                request = self._codec.decode(payload)
                send_frame(sock, self._codec.encode(handle_request(client, request)))
                if isinstance(request, FinalModel):
                    logger.info("Federated learning finished")
                    return
        finally:
            sock.close()

    def _connect(self) -> socket.socket:
        """Connect with retries and exponential backoff (the server may start later)."""
        delay = self._retry_delay
        for attempt in range(1, self._connect_retries + 1):
            try:
                sock = socket.create_connection(self.server_address)
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                _enable_keepalive(sock)  # between rounds the client waits for the server: detect a lost server
                logger.info("Connected to server %s", self.server_address)
                return sock
            except ConnectionRefusedError:
                if attempt == self._connect_retries:
                    raise
                logger.warning("Connection refused by %s (attempt %d/%d), retrying in %.1fs",
                               self.server_address, attempt, self._connect_retries, delay)
                time.sleep(delay)
                delay = min(delay * 2, 30.0)
