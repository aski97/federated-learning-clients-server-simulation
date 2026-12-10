"""TCP transport: message framing over real sockets and behaviour when a client misbehaves."""
import os
import socket
import tempfile
import threading
import time
import unittest

from foedus import FinalModel, GlobalModel
from foedus.transport import ClientUnavailable, TcpServerTransport
from foedus.transport.codec import PickleCodec
from foedus.transport.tcp import receive_frame, send_frame
from tests.clients import TinyServer


class TestFraming(unittest.TestCase):

    def setUp(self):
        self.sender, self.receiver = socket.socketpair()
        self.addCleanup(self.sender.close)
        self.addCleanup(self.receiver.close)

    def test_message_split_in_small_pieces_is_reassembled(self):
        # TCP may deliver any number of bytes per recv, even part of the 4-byte length
        payload = os.urandom(3 * 1024 * 1024)
        frame = len(payload).to_bytes(4, 'big') + payload

        def send_in_pieces():
            split = 3 * 1366  # the header and the beginning of the payload 3 bytes at a time, then the rest
            for start in range(0, split, 3):
                self.sender.sendall(frame[start:start + 3])
            self.sender.sendall(frame[split:])

        thread = threading.Thread(target=send_in_pieces)
        thread.start()
        self.assertEqual(receive_frame(self.receiver), payload)
        thread.join()

    def test_consecutive_messages_keep_their_boundaries(self):
        messages = [b'', b'a', os.urandom(70000)]
        for message in messages:
            send_frame(self.sender, message)
        self.assertEqual([receive_frame(self.receiver) for _ in messages], messages)

    def test_connection_closed_between_messages_returns_none(self):
        send_frame(self.sender, b'last')
        self.sender.close()
        self.assertEqual(receive_frame(self.receiver), b'last')
        self.assertIsNone(receive_frame(self.receiver))

    def test_connection_closed_inside_a_message_is_an_error(self):
        self.sender.sendall((100).to_bytes(4, 'big') + b'only 20 bytes here..')
        self.sender.close()
        with self.assertRaises(ConnectionError):
            receive_frame(self.receiver)


def wait_for_port(transport: TcpServerTransport, timeout: float = 30) -> int:
    """Port of a transport whose connect() runs in another thread, once it accepts connections."""
    deadline = time.time() + timeout
    while transport.port is None and time.time() < deadline:
        time.sleep(0.01)
    return transport.port


class TestServerWithMisbehavingClient(unittest.TestCase):
    """A raw socket plays the client, so that it can do what a FederatedClient never does."""

    def run_server_with(self, fake_client, **transport_options):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        server = TinyServer(1, 3)
        server.enable_evaluations_plots(False)
        server.set_evaluations_dir(tmp.name)
        transport = TcpServerTransport(('localhost', 0), **transport_options)
        outcome = {}

        def serve():
            try:
                server.run(transport)
            except Exception as e:
                outcome['error'] = e

        thread = threading.Thread(target=serve, daemon=True)
        thread.start()
        port = wait_for_port(transport)
        with socket.create_connection(('localhost', port)) as sock:
            fake_client(sock)
        thread.join(timeout=30)
        self.assertFalse(thread.is_alive(), "the server must not wait forever for a lost client")
        return outcome.get('error'), port

    def test_client_disconnecting_stops_the_server_and_frees_the_port(self):
        def disconnect_after_first_model(sock):
            self.assertIsInstance(PickleCodec.decode(receive_frame(sock)), GlobalModel)

        error, port = self.run_server_with(disconnect_after_first_model)
        self.assertIsInstance(error, ClientUnavailable)
        with self.assertRaises(ConnectionRefusedError):  # the listening socket was closed
            socket.create_connection(('localhost', port)).close()

    def test_unexpected_reply_is_a_protocol_error(self):
        def reply_with_wrong_message(sock):
            request = PickleCodec.decode(receive_frame(sock))
            send_frame(sock, PickleCodec.encode(FinalModel(request.weights)))  # a ClientUpdate was expected

        error, _ = self.run_server_with(reply_with_wrong_message)
        self.assertIsInstance(error, TypeError)

    def test_client_that_stops_answering_hits_the_reply_timeout(self):
        # a hung client (e.g. SIGSTOP) keeps the connection open: only a timeout can stop the wait
        def hang_without_closing(sock):
            self.assertIsInstance(PickleCodec.decode(receive_frame(sock)), GlobalModel)
            # stay connected until the server gives up (it closes the connection) or 15 s pass
            sock.settimeout(15)
            try:
                self.assertIsNone(receive_frame(sock), "the server must close the connection of a hung client")
            except TimeoutError:
                self.fail("the server is still waiting for a hung client")

        error, _ = self.run_server_with(hang_without_closing, reply_timeout=1.0)
        self.assertIsInstance(error, ClientUnavailable)

    def test_keepalive_is_enabled_on_client_connections(self):
        # a client whose host disappears never closes the connection: TCP keepalive detects it
        transport = TcpServerTransport(('localhost', 0))
        thread = threading.Thread(target=transport.connect, args=(1,), daemon=True)
        thread.start()
        with socket.create_connection(('localhost', wait_for_port(transport))):
            thread.join(timeout=10)
            self.addCleanup(transport.close)
            server_side = transport._clients[0]._socket
            self.assertEqual(server_side.getsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE), 1)


if __name__ == '__main__':
    unittest.main()
