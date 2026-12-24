# Answer-only graph execution

Run from the root with the dependencies in the main README and CUDA.
Each training command needs a new output directory.

```sh
python -m v4.train --out runs/control
python -m v4.train --steps 2400 --out runs/long
python -m v4.train --steps 2400 --encoded --out runs/linear
python -m v4.train --steps 2400 --encoded --mixing --out runs/mix
python -m v4.validate runs/long
python -m v4.validate runs/mix
python -m v4.validate runs/mix --offset 14937 --hard
python -m v4.validate runs/mix --offset 14937
```

Training uses the anchored v3 workspace and five graph families with skip
edges. A batch supplies the graph, one query index per graph and the bit
at that index. Cross-entropy is applied only at that node after the last
round. Training unrolls the known graph depth (1–8). No execution trace
or target edge labels enter the loss. Optional --warmup N uses depth one
for the first N updates.

The encoded task permutes the 32 coordinates of both reference fields
using a single fixed permutation across examples. Node keys keep their
original encoding. The model learns a linear reference map. The --mixing
option restricts its rows to probability distributions. At validation
--hard uses each row's highest-weight coordinate. The graph still
supplies references and operation codes. The task measures recovery of a
shared encoding, not discovery of arbitrary relationships from raw text.

Training metrics use fixed depths. Validation evaluates saved weights with
a separate stopping rule. Each graph stops logically when all node
decisions repeat on consecutive rounds. The batch runs until all stop or
the node count is reached. Repeated predictions can be wrong. Exhausted
graphs count as errors. The rounds metric averages converged graphs only.
Accuracy measures the query, entire requires all nodes to match, and edges
measures top-one agreement on used references. Graph labels are used for
evaluation only. Use the same offset for paired comparisons.
