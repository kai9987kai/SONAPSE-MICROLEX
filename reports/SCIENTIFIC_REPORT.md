# Scientific report: language prediction per exported byte

## Design

We fixed the published Rayling Wordparts vocabulary, inference equations, training checkpoint lineage and dialogue partition. We independently reloaded both available upstream exports. We calibrated changes on the first 24 fit dialogues. The allocator considered row INT8 and shared-scale INT4 (four consecutive rows per scale) for each matrix using the public INT8 weights as its higher-precision source. It ranked candidates by calibration loss change per incremental compressed byte, then accepted a candidate only if its combined calibration loss fell and the serialized package fit the 147,781-byte ceiling. The starting point was the original row-INT4 export, losslessly wrapped in MICROLEX. Selected upgrades affected the first block's output and feedforward matrices, the second block's output matrix and the position table. No shared-scale proposal was selected on this checkpoint.

## Main finding

The adaptive model occupied 143,028 bytes, 4,753 fewer than upstream row INT4. Its development loss fell from 5.16893 to 5.08519 bits/target (22,105 assistant targets in 160 dialogues). For adaptive minus row INT4, the paired dialogue bootstrap 95% interval was [-0.09357, -0.07433]. Lossless repacking alone occupied 124,010 bytes with unchanged predictions. Within MICROLEX's own container, adaptive allocation spent an additional 19,018 bytes. The gain against the upstream package therefore combines entropy coding with selective restoration of precision.

We published the exports and test protocol at commit 362ccf9 before executing the MICROLEX test comparison. The locked comparison covered 16,842 targets in 119 dialogues. Adaptive loss was 5.15186, row INT4 was 5.23894 and INT8 was 5.04943. The paired difference was -0.08708 bits/target (95% dialogue bootstrap interval [-0.09845, -0.07510]). The exports satisfy the project's Level B size/loss criterion on this model and the lossless row export satisfies Level C. The adaptive model missed Level D on both partitions. The test gap to INT8 was 2.029%. This interval describes variation across dialogues conditional on one externally trained checkpoint.

## Interpretation

Ordinary lossless compression provided enough headroom to restore selected matrices to higher precision. The package then surpassed published row INT4 on size and likelihood. This experiment does not isolate superiority over every conventional allocation at the same byte count. Calibration used fit data seen by the upstream model. The published test split was previously accessible to the original authors. The independent dialogue audit found zero exact cross-split duplicate dialogues and zero pairs above the audit's 0.90 trigram cosine threshold; repeated turns and similar topics remain possible.

The browser smoke check generated the stock greeting for both exports. This demonstrates working offline inference. Factual dialogue, sustained instruction following and reasoning remain open capability questions. Test likelihood does not establish these properties. The paired raw losses, corpus hashes, and bootstrap protocol are bundled for reanalysis.
## Independent GRU runs

Across five independent 400-update training seeds (23–27), each row-INT4 GRU beat its matrix-INT4 counterpart on development loss. The difference ranged from 0.097 to 0.188 bits/target. INT8 was best on all five. Eight-row shared scales gave intermediate losses in every run. This architecture used a tied 40-dimensional embedding and no attention. Its absolute losses remained far above the externally trained Rayling checkpoint.

## Recovery and structured pruning

Starting from the seed-23 row-INT4 GRU, 80 additional updates with identical minibatches gave 7.9105 bits/target for supervised recovery, 7.9016 for QAT, 7.9138 for distillation and 7.9411 for combined QAT and distillation. Only one seed was tested for this comparison. At width 32, removing eight units ranked by causal ablation gave 8.3410 versus 8.7332 for embedding magnitude and 8.5888 for random pruning. All three pruned models degraded relative to the 7.9479 baseline. Compaction matched masked logits before requantization within 0.000002 on the checked windows.

## Near-identical size controls

Among 163 eligible alternate allocations, we evaluated the five nearest in file size to the frozen adaptive model, selected solely by byte count. They ranged from 142,981 to 143,026 bytes and scored 5.11381–5.14504 development bits/target. The adaptive export used 143,028 bytes and scored 5.08519. The closest alternative used two fewer bytes and scored 5.11507. This comparison tests which matrices receive higher precision within a single published checkpoint. No further test-set evaluations were used.
