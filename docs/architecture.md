# Architecture

foedus separates **what** server and clients do (the federated protocol) from **how** their messages travel (the
transport). The same `FederatedServer` and `FederatedClient` run in a single process for a simulation or on
different machines for a deployment; a new communication protocol only needs a new transport.

```
┌──────────────────────────────────────────────────────────────────────┐
│ Logic (no I/O)                                                       │
│   FederatedServer.run(transport)  ← the federated protocol, once     │
│   FederatedClient.fit / finish    ← data, model, local update        │
├──────────────────────────────────────────────────────────────────────┤
│ Messages (foedus.messages, plain data classes)                       │
│   GlobalModel(weights, config) → ClientUpdate(weights, gradients, n) │
│   FinalModel(weights)          → ClientReport(evaluations, ...)      │
├──────────────────────────────────────────────────────────────────────┤
│ ClientProxy: one client, wherever it is                              │
│   fit(GlobalModel) -> ClientUpdate    finish(FinalModel) -> Report   │
├──────────────────────────────────────────────────────────────────────┤
│ Transports (foedus.transport)                                        │
│   in_process: direct method calls   tcp: framing + codec (pickle)    │
└──────────────────────────────────────────────────────────────────────┘
```

## The federated protocol

`FederatedServer.run(transport)`:

1. builds the initial global model (`get_skeleton_model()`, reproducible with `enable_op_determinism`);
2. `transport.connect(number_clients)` waits for the clients and returns one `ClientProxy` per client;
3. for every round: sends `GlobalModel` to every client with `transport.call_all`, aggregates the `ClientUpdate`s
   in client id order (so the result does not depend on the connection order) and replaces the global model.
   The first `GlobalModel` carries the configuration: profiling settings and the local update required by the
   aggregation algorithm (`AggregationAlgorithm.client_config()`);
4. sends `FinalModel`, collects the `ClientReport`s, closes the transport and saves the run (`results/`).

`FederatedClient` answers:

- `fit(GlobalModel)`: evaluates the received model on the local test set, runs the local update starting from it
  (`LocalUpdate.TRAIN`: local epochs; `GRADIENT`: full gradient, no training; `FEDREP`: personal head, then shared
  base) and returns the update;
- `finish(FinalModel)`: evaluates the final model and returns every evaluation (accuracy, loss, confusion matrices
  of every global and locally trained model), the training configuration and the profiling data.

Before the first request the transport calls `prepare()`: it loads the dataset and builds the model, once.

## Reproducibility

`enable_op_determinism(seed)` makes TF operations deterministic and gives each party its own random state:

- the server sets the seed right before building the initial model;
- every client sets the seed in `prepare()`, before loading data and building its model (e.g. dropout seeds), and
  shuffles its data with its own generator.

So a run does not depend on the transport or on the order in which clients run: TCP and in-process runs of the same
seeded configuration give bit-identical models and evaluations (`tests/test_transport_equivalence.py`). The seed is
global to the process: parties sharing a process are prepared one at a time (`InProcessTransport` does it).

## Transports

`foedus/transport/base.py` defines the interfaces:

- `ClientProxy`: `fit(GlobalModel) -> ClientUpdate`, `finish(FinalModel) -> ClientReport`, and the payload bytes
  exchanged with the client (`bytes_sent`, `bytes_received`; `None` when nothing is transmitted);
- `ServerTransport`: `connect(number_clients) -> list[ClientProxy]`, `call_all(clients, call)` (default: concurrent
  calls, one thread per client; the first failure is raised without waiting for the other clients) and `close()`;
  its `name` is stored in the run's `config.json`;
- `handle_request(client, request)`: the client side of every transport, which answers a request with the client's
  method;
- `ClientUnavailable`: raised by a proxy when its client cannot be reached anymore; the run stops.

### In process (`in_process.py`)
`InProcessTransport(clients)` calls the client objects directly, one at a time (they share the TF runtime of the
process). Requests and replies are copied, so that neither side can modify the other's arrays, as over a network.

### TCP (`tcp.py`)
`TcpServerTransport(address)` listens and accepts `number_clients` connections; each becomes a `TcpClientProxy` that
sends a request and waits for the reply. `TcpClientTransport(server_address).run(client)` prepares the client,
connects (with retries and exponential backoff) and answers requests until the final model. Each message is framed as
4 bytes with the payload length (big endian) followed by the payload; the codec (`codec.py`, pickle by default)
converts messages to bytes.
A client whose host disappears is detected by TCP keepalive (about two minutes); a client that is alive but stops
answering is detected only with `TcpServerTransport(address, reply_timeout=seconds)`, which must be longer than the
slowest local update of a round (default: no limit). Either way the proxy raises `ClientUnavailable`.

### Adding a transport
For a new protocol (gRPC, WebSocket, MQTT, ...):

1. a `ClientProxy` whose `fit`/`finish` send the request to the client and return its reply (raise
   `ClientUnavailable` when the client is lost);
2. a `ServerTransport` whose `connect` waits for the clients and returns their proxies; override `call_all` only if
   the protocol has its own way to call many clients;
3. a client-side runner that receives requests, answers them with `handle_request(client, request)` and stops after
   `FinalModel`.

A protocol without request/response (e.g. publish/subscribe) implements the proxy with a request topic, a reply
topic and a correlation id. `FederatedServer`, `FederatedClient` and the aggregation algorithms do not change.
