#!/bin/bash

for ((i=0; i<6; i++)); do
    xterm -e "uv run python client.py $i" &
done