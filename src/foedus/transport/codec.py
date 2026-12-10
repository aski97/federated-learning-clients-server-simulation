"""Conversion of messages to bytes for the transports that send them over a connection."""
import pickle


class PickleCodec:
    """
    Python pickle: any message, numpy arrays included. Only for trusted peers: decoding pickle data can run
    arbitrary code.
    """

    @staticmethod
    def encode(message) -> bytes:
        return pickle.dumps(message, protocol=pickle.HIGHEST_PROTOCOL)

    @staticmethod
    def decode(data: bytes):
        return pickle.loads(data)
