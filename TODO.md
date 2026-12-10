# TODO — attività immediate (aggiornato)

Aggiornamento esteso del TODO con focus su profiling client-side e priorità operative. Elenco sintetico e azioni concrete per le prossime modifiche.

## Obiettivi principali
- Stabilità e coerenza dei formati (weights/gradients come list[numpy.ndarray]).
- Robustezza rete (shutdown, retry, timeouts configurabili).
- Profiling client efficiente, persistente e configurabile.
- Serializzazione sicura/performante e test coverage minimo.

---

## Priorità Critica (da fare subito)
1. Aggregation / weights format
   - Rifattorizzare AggregationAlgorithm (già iniziato) e adattare tutte le chiamate nel codice per usare list[numpy.ndarray].
   - Aggiungere assert/validator che controllino che self.weights e client payload siano liste prima di aggregare.
   - Test unitari semplici che verificano compatibilità con keras.Model.get_weights()/set_weights().

2. Networking / lifecycle
   - [x] Ciclo del server senza thread né condition variable: `FederatedServer.run(transport)` (vedi sezione
     "Architettura" sotto); un client che si disconnette ferma il run con `ClientUnavailable` invece di bloccarlo.
   - [x] Retry esponenziale lato client configurabile (`TcpClientTransport(connect_retries, retry_delay)`).
   - [x] Client persi o bloccati su TCP: keepalive sempre attivo (host sparito rilevato in ~2 minuti) e
     `TcpServerTransport(reply_timeout=...)` per un client vivo che non risponde; il primo fallimento ferma il run
     senza aspettare gli altri client.
   - [ ] Timeout configurabile sull'attesa delle connessioni dei client (`accept`).

3. Messaggistica / serializzazione
   - [x] Schema dei messaggi: dataclass in `foedus/messages.py` (GlobalModel, ClientUpdate, FinalModel, ClientReport).
   - [x] Serializzazione sostituibile: codec in `foedus/transport/codec.py` (pickle per ora).
   - [ ] Versioning minimo dei messaggi; codec sicuro per peer non fidati (msgpack/protobuf al posto di pickle).
   - [ ] Dimensione massima opzionale dei messaggi.

4. Logging
   - Rimuovere `logging.basicConfig` dai moduli della libreria (`foedus/server.py`, `foedus/client.py`); lasciare la
     configurazione negli script degli esperimenti.

---

## Profiling client (design e tasks)
Obiettivo: profiling utile per debug/benchmark ma non intrusivo per esperimenti su larga scala.

1. Design delle modalità (implementate/da finalizzare)
   - none: disabilitato.
   - light: tempo totale di training + peak RAM via resource (basso overhead).
   - tracemalloc: memoria dettagliata via tracemalloc (moderato).
   - trace: trace delle istruzioni (alto overhead) — usare solo quando necessario.
   - sampled: modalità che campiona N epoche o 1 epoca ogni K per ridurre overhead.

2. Tasks pratici
   - Centralizzare modalità e parametri di profiling in `FederatedClient` (`_profiling_mode`, `_profiling_sample_per_epoch`, `_profiling_sample_rate`).
   - Attivazione via configurazione del primo `GlobalModel` (`config`): profiling (bool), profiling_mode (str), sample_per_epoch (bool), sample_rate (int).
   - Persistenza: salvare risultati profiling per client in file JSON/npz nella directory `logs/profiling/client_{id}_round_{r}.json` (opzionale) — implementare writer asincrono o a fine round.
   - Formato di output standard: { round, mode, total_time, peak_mem, epoch_times:[], epoch_mem_peaks:[], instructions (if trace) }.
   - API per esportare i risultati aggregati sul server (ricevere e salvare `info_profiling` nel CLIENT_EVALUATION): server salva per-client file e opzionalmente genera CSV/JSON aggregato.

3. Ottimizzazioni
   - Evitare `trace` di default; usarlo solo su richiesta e loggare un avviso.
   - Usare tracemalloc per memorie dettagliate; fallback a resource su piattaforme non supportate.
   - Per grandi esperimenti, raccomandare `light + sampled` come default.

---

## Correttezza degli algoritmi (revisione e correzione del 2026-12-08)

Confronto con i paper di riferimento e con i più recenti (FedAda², NeurIPS 2025). Analisi completa e script di
verifica in `papers/REVISIONE_ALGORITMI.md` e `papers/verifiche/` (cartella locale non tracciata).
Già corretti: FedAvg, FedMiddleAvg (= FedOpt con server SGD η=0,5), FedMedian.

Fatto:
- [x] **FedRep** (Collins 2021, Alg. 1): il client conserva la head tra i round, allena head (10 epoche, base
  ferma, BatchNorm compresa) e poi base (5 epoche, head ferma), invia solo la base; la valutazione federata usa la
  head personale.
- [x] **FedSGD** (McMahan 2017): il client invia il gradiente su tutti i dati locali nel modello ricevuto, senza training.
- [x] **FedAdam/FedYogi/FedAdagrad** (Reddi 2021, Alg. 5): niente bias correction, τ=1e-3, v₀=τ², β2=0,99,
  FedAdagrad con β1=0; default lr server 1e-2 (Adam/Yogi) e 1e-1 (Adagrad).
- [x] **FedAvgMomentum** (Hsu 2019): `m = βm + Δ`, default β=0,9 e lr server 1 (β=0 ⇒ FedAvg).
- [x] **Stato dell'ottimizzatore client** riportato a ogni round ai valori che aveva appena creato (non sempre
  zero: accumulatori di Adagrad, loss scale), la schedule riparte; in FedRep anche all'inizio di ogni fase.
- [x] **Statistiche di BatchNormalization** (array non addestrabili): gli ottimizzatori del server
  (FedMiddleAvg, FedAvgMomentum, FedAdam, FedYogi, FedAdagrad) le aggiornano con la media dei client invece del
  loro passo, che poteva portare la varianza sotto zero.
- [x] Il server comunica ai client il comportamento richiesto dall'algoritmo (`AggregationAlgorithm.client_config()`).
- [x] Test riscritti sui paper (`tests/test_aggregation.py`, `tests/test_client.py`).
- [x] Esperimento MNIST: `server.py --algo <nome>`.

Da fare:
- [ ] Rigenerare i benchmark: quelli legacy di FedAvgMomentum e FedAdam sono stati prodotti con le formule errate e
  non sono confrontabili; anche gli altri benchmark MNIST/ultracortex (client Adam) avevano lo stato dell'ottimizzatore
  conservato tra i round. Ultracortex `FedAdam_48r_6c` e `FedMiddleAvg_48r_6c` sono stati prodotti con il passo del
  server applicato anche alle statistiche di BatchNormalization.
- [ ] Tarare il learning rate server di FedAdam/FedYogi/FedAdagrad/FedSGD per ogni dataset (Reddi, Tabella 8).
- [ ] Quando si aggiunge un algoritmo con logica lato client (FedProx: termine prossimale nella loss; SCAFFOLD:
  variabili di controllo), estrarre l'aggiornamento locale da `FederatedClient` in strategie (una classe per ogni
  `LocalUpdate`, con caricamento del modello globale, training e payload da inviare) invece di aggiungere rami.

## Bug del training trovati durante la taratura su BNCI (2026-12-09)

- [x] **Regolarizzazione mai applicata**: dal giugno 2024 (`cac8ffe`, ciclo di training personalizzato) i
  `kernel_regularizer` dei modelli non entravano nella loss (Keras li aggiunge solo dentro `model.fit`).
  L1 su BNCI e L2(0,01) su ultracortex erano inattivi in tutti i benchmark. Ora `foedus.training.regularization_loss`
  li aggiunge in `FederatedClient` e `CentralizedLearning`.
- [x] **Loss come media sui batch**: la loss riportata (test e training) era la media delle loss dei batch, quindi
  l'ultimo batch incompleto pesava come uno intero (BNCI: 72 campioni = 32+32+8, loss sovrastimata di ~0,05).
  Ora è la media sui campioni. L'accuratezza non cambia; le loss dei benchmark legacy hanno questo errore.

## BNCI2014_001: nuovo modello (2026-12-09)

Input = feature dello spazio tangente (vettore di una matrice di covarianza 22×22), non un segnale nel tempo.
Selezione su validazione (25% del training di ogni client), 3 seed per configurazione, simulatore in-process
validato contro il framework (stessa accuratezza):
- regressione logistica + L2(1e-3) + standardizzazione per client > MLP (16/64) > Conv1D precedente;
- client SGD lr 0,01, 5 epoche locali; FedAvg (FedAvgM β=0,5 e FedMiddleAvg equivalenti entro il rumore;
  FedAdam/FedYogi e momentum alto fanno overshooting con questo modello).
- Risultato (framework, test): **0,753** (benchmark migliore precedente 0,705); centralizzato 0,731–0,747;
  logistica per soggetto (personalizzata, sklearn) 0,769. Soggetti 2 e 5 restano sotto 0,62.
- [x] Promosso a benchmark `FedAvg_32r_9c_linear`.
- [ ] Personalizzazione (es. FedRep con un MLP base+head) per avvicinarsi a 0,769 sui soggetti difficili.

## Ultracortex: qualità dei dati (2026-12-10)

Dati grezzi: https://github.com/aski97/Ultracortex-EEG-2024-Dataset (clonato in `~/tests_tff/Ultracortex-EEG-2024-Dataset`).
- Nessun segnale decodificabile con i metodi standard: in cross-validation sul training CSP+LDA, MDM, spazio
  tangente + regressione logistica (6 bande) e band-power stanno tra 0,46 e 0,58; sui dati grezzi sinistra/destra
  0,521 e immaginazione/riposo 0,511 (soggetto migliore p=0,07 al test di permutazione).
- Cause probabili, visibili nei file grezzi:
  - tempi irregolari: 3 s registrati con 975–2150 campioni (325–716 Hz "effettivi"), poi ricampionati a 750;
  - canali saturati vicino al fondo scala OpenBCI (±187 500 µV) e ampiezze che variano di 1000× tra sessioni;
  - 141/924 file con rango ≤ 3 su 16 canali; nel dataset preprocessato il 16% dei trial ha rango ≤ 4,
    anche nei test set.
- Il benchmark 0,614 è nel rumore: test set di ~21 trial per client, riusato per confrontare più algoritmi.
- [x] Client robusto: covarianze regolarizzate (prima andava in crash con pyriemann recente), trial degeneri
  esclusi solo dal training, percorso dati indipendente dalla cartella di lancio.
- [ ] Prima di tarare modelli: riacquisire o ripulire i dati (timestamp reali dei campioni, controllo del
  contatto degli elettrodi/impedenze, scarto dei canali saturati), oppure usare l'esempio solo come demo del
  framework.
- [x] Controllo qualità per trial dei file grezzi (`experiments/ultracortex_eeg/qc.py` →
  `datasets/raw_qc.csv`): 261/924 trial utilizzabili; il rumore di rete a 50 Hz fa da orologio e mostra che i file
  "3 s" durano in realtà da ~2,2 s (ricampionati) a ~9 s (clock della scheda).
- [x] **Studio sui client rumorosi** (`experiments/noisy_clients/study.py`, 72 run: k ∈ {0,2,4,6} client BNCI
  corrotti con i difetti di Ultracortex nelle proporzioni misurate × 3 aggregatori × controllo qualità sì/no × 3
  seed). Variazione dell'accuratezza finale di ogni soggetto rispetto allo stesso soggetto senza client corrotti:
  - i client puliti perdono poco con FedAvg (−1,5/−2,2 punti) e con il controllo qualità lato client quasi
    niente (+0,2 / −0,1 / −1,4 punti per k = 2/4/6);
  - FedMedian e FedTrimmedMean **non aiutano**: tolgono ai client puliti −2/−6 punti, più di FedAvg, anche con
    il controllo qualità. I difetti non producono aggiornamenti anomali (ogni client standardizza le proprie
    feature): i client corrotti sono poco informativi, non avversari, e gli aggregatori robusti scartano
    informazione utile dei soggetti eterogenei;
  - i client corrotti restano vicini al caso (−20/−32 punti, accuratezza ~0,53–0,57): il loro test set è corrotto
    come il training; il controllo qualità recupera ~3 punti, la distorsione temporale non è rilevabile.
  - Conclusione: con dati come quelli di Ultracortex conviene FedAvg + controllo qualità lato client, non
    l'aggregazione robusta.
- [ ] Ablazione per tipo di difetto (temporale / trial degeneri / canali) per capire quale pesa di più.

## Architettura: logica separata dai trasporti, package `foedus` (2026-12-10)

- [x] `FederatedServer`/`FederatedClient` contengono il protocollo federato senza comunicazione; i messaggi sono
  dataclass (`foedus/messages.py`); il server vede i client come `ClientProxy`; i trasporti (`foedus/transport/`:
  in processo, TCP) consegnano i messaggi. Dettagli e guida per aggiungere un trasporto in `docs/architecture.md`.
- [x] Ogni client ha il proprio stato casuale (`enable_op_determinism(seed)`): il risultato non dipende dal
  trasporto né dall'ordine dei client; il server aggrega sempre in ordine di id.
- [x] Verifica di non regressione: su 5 algoritmi (FedAvg, FedAdam, FedSGD, FedRep, FedMedian) il nuovo TCP e la
  simulazione in processo danno pesi, valutazioni e configurazioni identici bit per bit al vecchio framework;
  BNCI (32 round, 9 client) riproduce il benchmark `FedAvg_32r_9c_linear` identico sia in processo (30 s) sia con
  i processi `server.py` + 9 `client.py` su TCP.
- [x] Package rinominato `foedus` (latino "patto", radice di *federated*), moduli in snake_case, `examples/` →
  `experiments/`, strumenti generici dei risultati nel comando `foedus-results`, documentazione in `docs/`.
- [ ] Rinominare il repository GitHub in `foedus` (Settings → General) e aggiornare il remote locale.
- [ ] Nuovi trasporti (gRPC, MQTT, ...) per il deploy su dispositivi.
- [ ] Client sampling e client che entrano/escono durante il training (oggi tutti i client partecipano a ogni round).
- [ ] Debito tecnico: `AggregationAlgorithm.aggregate_weights` riceve ancora il vecchio dizionario
  `{client_id: {'weights', 'gradients', 'n_training_samples'}}`, che `FederatedServer._aggregate` costruisce dai
  `ClientUpdate`. Passare direttamente la lista ordinata di `ClientUpdate` toglierebbe la conversione e le chiavi
  stringa (cambia l'API per chi scrive un algoritmo: farlo insieme a tutti gli algoritmi e ai loro test).
- [ ] Debito tecnico: il seed di `enable_op_determinism` è globale per il processo (`keras.utils.set_random_seed`),
  quindi server e client nello stesso processo vanno preparati uno alla volta (vedi `FederatedClient.prepare`).
  Un `keras.random.SeedGenerator` per client renderebbe la preparazione indipendente dall'ordine.
- [ ] Debito tecnico: `logging.basicConfig` e `TF_CPP_MIN_LOG_LEVEL` sono impostati all'import di `foedus.server`,
  `foedus.client` e `foedus.centralized`: una libreria non dovrebbe configurare il logging dell'applicazione;
  spostarli negli script degli esperimenti. Il blocco `--inprocess` è ripetuto nei tre `server.py`: un helper
  diventa utile con un quarto esperimento.
- [ ] Debito tecnico: la struttura del modello arriva agli algoritmi di aggregazione per pezzi. Il server imposta
  l'attributo `AggregationAlgorithm.trainable_arrays` prima del primo round, FedRep riceve `n_head_arrays` dal
  costruttore e lo valida solo quando aggrega, FedSGD riconosce gli array non addestrabili dai gradienti `None`.
  Quando un algoritmo avrà bisogno di altre informazioni sul modello (nomi dei layer, forme, head scelta per
  layer invece che per array), passare a tutti gli algoritmi un'unica descrizione del modello costruita dal
  server; farlo insieme al cambio di firma di `aggregate_weights` descritto sopra.

---

## Backlog ottimizzazioni prestazioni (analisi del 2026-12-08)

Macchina di riferimento: i7-1165G7 (4 core fisici / 8 thread), 7,6 GB RAM, WSL2, solo CPU (nessuna GPU).
Lato server il costo è trascurabile (aggregazione ~16 ms, invio ~8 ms per round): il tempo si spende nei client.
Gli script di misura usati sono descritti in ogni voce, così da poter ripetere il confronto prima/dopo.

### Fatto
- [x] **Loop training/valutazione del client** (oggi `FederatedClient`): un solo forward compilato per batch (prima: forward eager extra
  per la metrica, somma dei gradienti in eager, 3 passaggi sul test set incluso `model.predict()`).
  Round client EMNIST (103 campioni, 40 epoche): 4,96 s → 1,47 s. Client 6000 campioni, 2 epoche: 19,2 s → 3,3 s.
  Pesi, gradienti, metriche federate e confusion matrix identici bit per bit al codice precedente.
  ⚠️ Nei modelli con BatchNormalization (ultracortex) le moving statistics ora si aggiornano 1 volta per batch
  invece di 2 (il forward extra usava `training=True`): i nuovi run ultracortex non sono confrontabili 1:1 con i
  benchmark legacy.
- [x] **Loop di `CentralizedLearning`**: stessa ottimizzazione. MNIST centralizzato, 5 epoche: 6,9 s → 3,2 s.
  Pesi e metriche di test identici. La *train accuracy* per epoca ora è calcolata dalle predizioni dello step
  (come `model.fit`) e non più con un secondo forward dopo l'aggiornamento dei pesi: la curva può differire (≤ 5%).
- [x] **Tempi nel `config.json` dei run** (`timing`: totale, attesa client, parte federata, durata di ogni round).

### Da fare (in ordine di impatto)
1. **Limitare i thread di TensorFlow per client** — impatto ALTO con più client in parallelo.
   - Problema: ogni processo client usa di default tutti gli 8 thread logici → N client si contendono 4 core.
   - Misure (client 6000 campioni, 2 epoche, loop ottimizzato):

     | client in parallelo | thread di default | 1 thread/client |
     |---|---|---|
     | 1 | 2,8 s | 2,05 s |
     | 4 | ~9,5 s | ~4,0 s |
     | 8 | 21–26 s | 5–8 s |
   - Come: opzione `--threads` negli esempi e/o `FederatedClient.set_num_threads(n)` che chiama
     `tf.config.threading.set_intra_op_parallelism_threads(n)` / `set_inter_op_parallelism_threads(1)` prima di
     qualsiasi op TF (oppure env `TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1` negli script di lancio).
     Default suggerito: `max(1, core_fisici // n_client)`.
   - Rischio: il numero di thread può cambiare l'ordine delle riduzioni → differenze numeriche minime rispetto ai
     benchmark. Verificare l'uguaglianza dei pesi con 1 thread vs default su un round.
   - RAM: ~500 MB per client (8 client ≈ 4 GB di picco): con 10+ client sulla macchina di riferimento si è al limite.

2. **Inviare i pesi aggregati in float32** — impatto BASSO-MEDIO (banda/serializzazione).
   - Problema: `AggregationAlgorithm.compute_avg` lavora in float64 e il server invia float64: il `GlobalModel`
     raddoppia dal round 1 (MNIST: 261 KB → 522 KB; BNCI ~520k parametri: ~2 MB → ~4 MB).
     Il client riconverte comunque in float32 con `set_weights`.
   - Come: convertire al dtype del modello solo nel `GlobalModel` inviato (`FederatedServer.run`), mantenendo float64 come
     stato interno del server (FedMiddleAvg/FedAvgMomentum/FedAdam usano il modello federato precedente).
   - Verifica: pesi ricevuti dai client identici bit per bit prima/dopo.

3. [x] **Ricezione messaggi con buffer preallocato** (fatto nel trasporto TCP, `foedus/transport/tcp.py`):
   `recv_into` su un buffer della dimensione del messaggio, anche i 4 byte di lunghezza letti in loop (prima
   `recv(4)` poteva restituirne meno e `data += packet` copiava in modo quadratico). Coperto da `tests/test_transport_tcp.py`.

4. **Compilare l'intera epoca** (`tf.data` + loop dentro `tf.function`) — impatto MEDIO sui client piccoli.
   - Dopo l'ottimizzazione resta ~10 ms di overhead Python per step: domina con pochi campioni e molte epoche
     (MNIST: 40 epoche × 3–4 batch).
   - Rischio: shuffle e ordine dei batch devono restare identici (oggi il generatore del client, `self._rng`); verificare uguaglianza
     bit per bit con l'harness di confronto.

5. [x] **Plot finali del server**: solo salvataggio PNG nella cartella del run, con figure create senza pyplot
   (nessun backend grafico, nessuna finestra che blocca la fine del run). `CentralizedLearning` mostra ancora le
   sue figure con `plt.show()`.

6. **Costi fissi per processo** — impatto ALTO sui run corti, difficile da ridurre.
   - Import di TensorFlow: 5–34 s per processo (dipende dalla cache del disco WSL, non da CUDA); prima valutazione
     ~1 s di tracing (era ~2,5 s con `predict()`).
   - Per gli esperimenti la simulazione in processo (`InProcessTransport`, `--inprocess`) paga l'import una volta
     sola. Su TCP: lanciare i client subito in parallelo al server (il client riprova la connessione con backoff
     1-2-4-8 s: ridurre `retry_delay` di `TcpClientTransport` per non perdere secondi).

7. **Log più leggeri** — impatto BASSO.
   - La confusion matrix viene loggata a INFO a ogni valutazione (2 volte per round per client): spostarla a DEBUG.

### Note (non ottimizzabili lato codice)
- Il FL è sincrono: ogni round dura quanto il client più lento. Con EMNIST non-IID i client hanno 73–400+ campioni.
  Ridurlo richiede scelte di protocollo (client sampling, FL asincrono, epoche adattive), non ottimizzazioni.

---

## Priorità Media (migliorie e refactor)
1. Persistenza / Resume
   - Checkpoint federated model (.npz/.npy) e metadata (round corrente).
   - API `save_federated_weights` / `load_initial_weights` robuste (gestire permissive formats).

2. Tests
   - [x] Logica del server senza rete (`tests/test_server.py`), framing e client che si comportano male
     (`tests/test_transport_tcp.py`), equivalenza TCP in loopback / in processo (`tests/test_transport_equivalence.py`).
   - [ ] Retry di connessione del client.

3. CLI / config
   - Aggiungere file di configurazione YAML per esperimenti (server address, n_clients, profiling_mode, timeouts).
   - CLI wrapper per lanciare server e client con config.

4. Security & performance
   - Valutare switch a msgpack/protobuf per messaggi pesanti.
   - Aggiungere opzione TLS (ssl.wrap_socket) per canale sicuro.

---

## Priorità Bassa (feature, deployment)
- Docker / docker-compose per avviare server + N clients.
- Endpoint metrics Prometheus + esempio dashboard.
- Compressione/quantizzazione dei pesi per uso in rete limitata.
- Algoritmi avanzati: FedProx, SCAFFOLD, secure aggregation.

---

## Esempio di next-steps immediati (ordine operativo)
1. Implementare salvataggio profiling lato client (JSON) e invio `info_profiling` al server.
2. Rimuovere basicConfig dai moduli e aggiungere la configurazione del logging negli script degli esperimenti.