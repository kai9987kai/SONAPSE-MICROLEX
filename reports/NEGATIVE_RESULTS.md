# Results invalidated during development
The first GRU sweep used NumPy views of PyTorch state. Reloading each export for scoring mutated the source used to build later exports in that sweep. Those scores were discarded. The corrected exporter takes independent array copies before comparison. Rayling candidate weights are loaded from external binary files and were independent of the evaluator model.
The frozen adaptive export missed the 2% INT8 retention threshold on both partitions. It retains one externally trained seed. The matrix-INT4 Rayling source artifact was unavailable in the inspected revision. The original three-way ordering remains partially reproduced.

The GRU distillation arms failed to beat matched supervised recovery on this seed. Removing 20% of the GRU width degraded development loss with every ranking. Causal ranking preserved more predictive performance than either tested alternative. Scale sharing was not selected by the Rayling allocator.
