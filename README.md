# SONAPSE-MICROLEX

CPU-first experiments measuring predictive language capability per complete exported byte. The first release includes a reproduced external baseline, locally trained tied GRUs, a mixed-precision allocator, a NumPy runtime and an offline browser playground.

| Wordparts export | Package bytes | Development bits/target | Held-out test bits/target |
|---|---:|---:|---:|
| Original INT8 | 253,916 | 4.97899 | 5.04943 |
| Original row INT4 | 147,781 | 5.16893 | — |
| MICROLEX lossless repack of row INT4 | 124,010 | 5.16893 | 5.23894 |
| MICROLEX adaptive INT4/INT8 | 143,028 | 5.08519 | 5.15186 |

The original and repacked row-INT4 exports have identical decoded weights. Evaluation scores assistant wordpieces and turn ends. All runtime computation expands weights to floating point. See [the scientific report](reports/SCIENTIFIC_REPORT.md), [negative findings](reports/NEGATIVE_RESULTS.md) and [source attribution](evidence/ATTRIBUTION.md).

## Run offline

From this checkout with Python and NumPy installed:

    python runtime.py exports/rayling-adaptive.microlex --prompt "Hello!"
    python runtime.py exports/rayling-adaptive.microlex
    python -m http.server 8765 --bind 127.0.0.1

Open [the local workbench](http://127.0.0.1:8765/workbench/) in a modern browser. The workbench streams generation locally, switches between the two Rayling-derived models and reads the measured development results. The Python runtime also supports the GRUs. The released models learn stock dialogue patterns and may produce incorrect or irrelevant responses.

See [reproduction commands](reports/REPRODUCIBILITY.md) and [the file format](FORMAT.md). The current checkpoint prioritizes the sub-150,000-byte experiment. The wider M01–M22 research programme is ongoing.
