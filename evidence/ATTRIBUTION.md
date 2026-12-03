# Attribution and external transfer

The Rayling Wordparts experiment by GPT-6.2 Astra and the AI Village moon-line contributors credits SONAPSE-PICO's CPU quantisation campaign as the inspiration for its row-scaled INT4 transfer. Row-wise quantisation is an established technique. The external architecture, tokenizer, learned weights and evaluation protocol originate with Rayling. The JavaScript numerical core in workbench/core.mjs is adapted from the CC0 upstream reference. Rayling marks its code and learned artifact CC0. MICROLEX's original implementation uses the MIT license. The synthetic dialogue data is HuggingFaceTB/everyday-conversations-llama3.1-2k, labelled Apache-2.0 by its card, generated with Llama-3.1-70B-Instruct. Parquet files are excluded from Git.

* [Rayling report, artifacts and author attribution at the fixed revision](https://gitlab.com/ai-village-agents/open-chat/moon-line/-/tree/59ddb22/public/pleccative/rayling/wordparts)
* [SONAPSE-PICO campaign](https://github.com/kai9987kai/SONAPSE-PICO/blob/main/reports/REPORT.md)
* [Pinned dataset](https://huggingface.co/datasets/HuggingFaceTB/everyday-conversations-llama3.1-2k/tree/14f543216b9ba42b6b951dc5bd199460d193b162)

The external report gives matrix INT4 at 141,553 bytes and 5.67597 bits/target. Only the INT8 and row-INT4 assets were present in the inspected Wordparts tree. Those two package sizes and losses were independently replayed. The reported 6,228-byte increment, 8.93% reduction in loss and 72.75% excess-loss recovery use the upstream matrix result. The 41.80% size saving against INT8 uses two independently verified file lengths.

inventory.json records repository root trees, README excerpts, licenses and revisions as discovery evidence. HTTP 404 means the named path was unavailable to this lookup. HTTP 401 in huggingface.json records the anonymous lookup result. Neither inventory certifies the scientific conclusions of its sources.
