# Reproduce the CPU checkpoint

Working directory is the repository root. Tested with Windows x64, Python 3.12.10, NumPy 2.4.3, CPU PyTorch 2.11.0 and PyArrow 23.0.1. Training/evaluation use two PyTorch threads. Runtime needs NumPy only. Acquisition requires public internet access once. Subsequent runs use the ignored .cache directory.

    python -m pip install -r requirements.txt
    python fetch_rayling.py
    python parent_source.py
    python data.py
    python campaign.py
    python paired.py
    python train.py --seed 23
    python recovery.py
    python prune.py
    python -m unittest -v

Repeat train.py with seeds 24 through 27 for the remaining independent initializations. Train defaults to 400 AdamW updates with 12 windows per update. campaign.py exports and evaluates mixed precision from the two public Rayling assets. paired.py computes the development interval. To replay the frozen test receipt, restore the released exports and reports/paired.json, then run python locked.py. Downloads of source blobs are verified against Git object hashes. Dataset digests and the original deterministic partition indices are recorded in evidence/dataset.json.

For the corpus audit install scikit-learn and run python audit_data.py. For the browser smoke test install playwright and its Chromium distribution, then run python browser_smoke.py. reports/browser.json records both observed responses.

The standard unit suite runs against exported packages without downloading the dataset. For raw upstream development replay, add the downloaded parent rayling directory to PYTHONPATH and execute its wordparts/rowtest.py with .cache/data, wordparts and wordparts/row4 as its three positional directories. The snapshots in evidence identify the fixed source blobs. inventory.py optionally refreshes repository discovery using GitHub CLI authentication.
For byte-matched controls run python allocation_controls.py. For runtime footprint and latency run python efficiency.py with psutil installed. Results are in reports/allocation_controls.json and reports/efficiency.json.

Run python rayling_granularity.py to reconstruct both INT4 granularities from the decoded public INT8 model. This development-only control uses the upstream Rayling packer. The original floating-point checkpoint is unavailable in the cached release. See reports/reconstructed_int4.json for exact on-disk sizes and input hashes.
