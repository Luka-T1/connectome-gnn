# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Directed link prediction (`benchmark --link-mode directed`): held-out ordered chemical pairs,
  reversed synapses as hard negatives, a bilinear decoder and in/out-degree heuristics. The
  default stays `undirected` and its results are unchanged.

## [0.1.0] - 2026-12-09

### Added

- Connectome container with CSV I/O and a download script for the OpenWorm c302 tables, plus a
  small offline fixture graph for tests.
- Structural node features and adjacency normalisation.
- Dense-adjacency GCN and GraphSAGE in plain PyTorch.
- Link-prediction baselines: preferential attachment, common neighbours and Adamic-Adar.
- Node classification (sensory / inter / motor) and held-out synapse prediction pipelines.
- `connectome-gnn` CLI with `benchmark` and `viz` commands, a results plot and a self-contained
  interactive HTML graph.
- Quickstart example and CI running ruff and pytest on CPU.

### Fixed

- Stronger layout gravity in the graph viewer keeps the pharyngeal cluster in view.
