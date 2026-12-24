# connectome-gnn

Graph neural networks (GCN and GraphSAGE, plain PyTorch) that classify neurons and predict missing synapses in the *C. elegans* connectome.

![CI](https://github.com/Luka-T1/connectome-gnn/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-CPU-ee4c2c)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

![Interactive connectome view](docs/assets/graph.png)

The screenshot is `docs/assets/connectome.html`, a self-contained page (no CDN, works offline) with colour-by true type / predicted type / correct-vs-wrong, layer toggles, search and zoom. The predictions are out-of-fold, so every neuron is scored by a model that never saw its label.

## Why this is interesting

*C. elegans* is the only animal whose whole nervous system has been mapped synapse by synapse: 302 neurons in the hermaphrodite, wired by directed chemical synapses and symmetric gap junctions. It is small enough to run on a laptop yet it is real biology, which makes it a clean testbed for a question neuroscience cares about: how much of a neuron's role (sensory, inter, motor) and of its connectivity is predictable from wiring alone? Graph neural networks are a natural tool, and a connectome is a useful stress test because it is tiny, heterogeneous (two edge types) and noisy.

## Quick start

```bash
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu && pip install -e ".[data]"
python scripts/download_data.py          # fetches the c302 tables (~360 KiB) -> data/*.csv
connectome-gnn benchmark && connectome-gnn viz
```

`benchmark` runs both tasks over 5 seeds (a few minutes on CPU), writes `results/results.json` and `docs/assets/results.png`. `viz` writes `docs/assets/connectome.html`. Tests need no network: `pip install -e ".[dev]" && pytest` (uses `tests/fixtures`, a 42-neuron subgraph).

## How it works

```
 c302 xls --download_data.py--> neurons.csv + edges.csv --> Connectome(chem [n,n], gap [n,n], type)
                                                              |
                          label-free structural features (log in/out degree, gap degree,
                          log weights, clustering) computed on the *training* graph only
                                                              |
        +-----------------------------+-----------------------------+
        | GCN: one symmetrised        | GraphSAGE: separate mean aggregators for incoming
        | D^-1/2 (A+I) D^-1/2         | chemical, outgoing chemical and gap-junction
        |                             | neighbours + self weight                      |
        +--------------+--------------+------------------+---------+
                       v                                 v
           node head: 3-way softmax            pair decoder: w . (z_u * z_v) + b
           (sensory / inter / motor)           (held-out synapse vs. non-edge)
```

Everything is dense (299 x 299), so there is no PyG or sparse-kernel dependency. Dependencies: torch, numpy, scikit-learn, matplotlib.

- **Neuron types** are derived by rule from the c302 tables: neurons in the `Sensory` sheet are sensory, remaining neurons with a neuron-to-muscle synapse are motor, everything else is inter. These are approximate labels, not curated WormAtlas classes (for example pharyngeal neurons default to inter).
- **Node classification:** stratified 60/20/20 split per seed, best-validation-epoch model.
- **Link prediction:** 10% validation and 10% test of connected neuron pairs (chemical and/or gap) are removed from both layers and from the features; negatives are unconnected pairs at 1:1. Training positives are also message-passing edges, as in standard GAE-style setups.
- **Directed link prediction** (`benchmark --link-mode directed`): ordered chemical pairs `i -> j` are held out, and only that direction is removed from the training graph; gap junctions and an existing `j -> i` synapse stay. Half of the negatives are held-out synapses with the direction reversed (where `j -> i` does not exist), the rest are random ordered non-synapses. The GNN decoder becomes bilinear, `z_i^T W z_j + b`, and the heuristics use in/out degrees and directed two-step paths.

## Results

Mean +/- std over 5 seeds (0-4), real connectome (299 neurons, 2279 chemical synapses, 552 gap junctions).

| Task | Model | Metric |
|---|---|---|
| Neuron type | Majority class | acc 0.383, macro-F1 0.185 |
| | LogReg (degrees) | acc 0.610 +/- 0.054, macro-F1 0.593 +/- 0.051 |
| | LogReg (features) | acc 0.617 +/- 0.049, macro-F1 0.598 +/- 0.053 |
| | GCN | acc 0.707 +/- 0.047, macro-F1 0.693 +/- 0.049 |
| | **GraphSAGE** | **acc 0.797 +/- 0.039, macro-F1 0.792 +/- 0.037** |
| Synapse prediction | Preferential attachment | AUC 0.710 +/- 0.021, AP 0.728 +/- 0.017 |
| | Common neighbours | AUC 0.848 +/- 0.005, AP 0.821 +/- 0.006 |
| | **Adamic-Adar** | **AUC 0.862 +/- 0.005, AP 0.854 +/- 0.004** |
| | LogReg (features) | AUC 0.727 +/- 0.016, AP 0.737 +/- 0.015 |
| | GCN | AUC 0.826 +/- 0.019, AP 0.813 +/- 0.022 |
| | GraphSAGE | AUC 0.855 +/- 0.012, AP 0.836 +/- 0.011 |

![Results](docs/assets/results.png)

Honest reading: GraphSAGE clearly beats the baselines for neuron type, partly because it separates incoming from outgoing chemical edges (GCN symmetrises them), so this compares architectures as configured, not only "GNN vs. no GNN". For synapse prediction the classical Adamic-Adar heuristic is as good as or better than both GNNs; with 299 nodes and structural-only features there is little for a learned model to add. With 5 seeds, differences of about one std (GraphSAGE vs. Adamic-Adar AUC) are not significant. No hyperparameter search was done.

### Directed synapse prediction

`connectome-gnn benchmark --link-mode directed`, same 5 seeds. It writes `results/results_directed.json` and `docs/assets/results_directed.png`.

| Model | AUC | AP |
|---|---|---|
| Preferential attachment (out x in degree) | 0.681 +/- 0.014 | 0.659 +/- 0.018 |
| Common neighbours (i -> k -> j) | 0.791 +/- 0.010 | 0.764 +/- 0.015 |
| Adamic-Adar (i -> k -> j) | 0.800 +/- 0.011 | 0.794 +/- 0.019 |
| Adamic-Adar (undirected, for reference) | 0.704 +/- 0.015 | 0.656 +/- 0.025 |
| LogReg (features) | 0.751 +/- 0.019 | 0.721 +/- 0.017 |
| GCN | 0.812 +/- 0.014 | 0.796 +/- 0.010 |
| **GraphSAGE** | **0.854 +/- 0.016** | **0.855 +/- 0.019** |

Here GraphSAGE has the highest mean, ahead of the directed Adamic-Adar score. Undirected Adamic-Adar gives a synapse and its reversal the same score, so it loses most of its advantage. The numbers are not comparable with the undirected table: the positives and negatives are different.

## Data sources and licenses

- Connectome tables: [OpenWorm c302](https://github.com/openworm/c302) `CElegansNeuronTables.xls` (MIT licence), compiled from White et al. 1986 and Varshney et al. 2011. The processed `data/neurons.csv` and `data/edges.csv` (about 50 KB) are derived from it; the raw `.xls` is not committed.
- Please cite the original authors if you use the data.
- Code: MIT, see `LICENSE`.

## References

- White, Southgate, Thomson, Brenner (1986). The structure of the nervous system of *C. elegans*. Phil. Trans. R. Soc. B 314.
- Varshney, Chen, Paniagua, Hall, Chklovskii (2011). Structural properties of the *C. elegans* neuronal network. PLoS Comput. Biol. 7(2).
- Kipf, Welling (2017). Semi-supervised classification with graph convolutional networks. ICLR.
- Hamilton, Ying, Leskovec (2017). Inductive representation learning on large graphs. NeurIPS.
- Adamic, Adar (2003). Friends and neighbors on the web. Social Networks 25.

## Future ideas

- Curated WormAtlas / NeuronID cell classes and neurotransmitter labels; the Cook et al. 2019 connectome.
- Synapse-weight regression.
- Hyperparameter search, attention and multi-relational variants, node-embedding baselines.
- Cross-dataset generalisation (other hermaphrodite/male or developmental stages).

## Roadmap / Releases

- **v0.1.0** (current): data pipeline, GCN/GraphSAGE, baselines, two tasks, CLI, interactive HTML, CI.
- **v0.2.0** (next): directed link prediction (done, on `main`), curated labels, hyperparameter sweeps, significance tests across more seeds.
