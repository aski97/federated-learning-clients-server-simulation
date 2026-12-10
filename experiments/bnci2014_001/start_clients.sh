#!/bin/bash

# Crea una cartella per i log, se non esiste
mkdir -p client_logs

echo "Avvio di 9 client in background (con log in /client_logs)..."

for ((i=1; i<=9; i++)); do  # one client per subject (1-9)
    # Avvia il client e salva il suo output (stdout e stderr)
    # in un file di log separato.
    uv run python client.py $i > client_logs/client_$i.log 2>&1 &
done

echo "Tutti i client sono stati avviati."