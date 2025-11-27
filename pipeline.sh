#!/bin/bash

python3 fetch.py
python3 preprocess.py
python3 features.py
python3 metrics.py
python3 sentiment.py
python3 clustering.py
python3 visualize.py
