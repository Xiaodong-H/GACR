Official implementation of "Enhancing Missing Data Imputation via Graph Aggregation and Contrastive Regularization".

## About

GACR is a lightweight missing data imputation method based on graph neural networks.

The method formulates tabular imputation as an edge-level prediction task on a bipartite graph, where samples and features are represented as two different types of nodes, and observed feature values are modeled as weighted edges. Missing values are then reconstructed by predicting the corresponding missing edges.

To improve imputation quality, GACR introduces a statistical sample relation graph and a contrastive regularization module. The relation graph enhances sample-node representations by aggregating information from similar samples, while contrastive learning improves representation consistency under random masking.

## Installation

Create and activate a conda environment:

```bash
conda create -n GACR python=3.12
conda activate GACR
````

Install dependencies:

```bash
pip install -r requirements.txt
```

Please also install compatible versions of **PyTorch** and **PyTorch Geometric** according to your CUDA environment.

## Example

Run the default experiment on the Diabetes dataset:

```bash
python main.py
```

## Acknowledgements

The early version of this method was reconstructed based on [GRAPE](https://github.com/maxiaoba/GRAPE) and [IGRM](https://github.com/G-AILab/IGRM). We sincerely thank the authors for their valuable contributions.

## Citation

The open-source license and standard citation format will be added after the paper is accepted.

```
```

