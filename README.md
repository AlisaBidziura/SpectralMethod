# Spectral Analysis of Financial Transaction Networks

**Research project in graph theory, network science, and graph machine learning**

An applied research study on structural representations of financial transaction networks, spectral graph analysis, and graph-based methods for identifying anomalous transaction patterns.

The repository contains the research manuscript, experimental implementations, graph-structural analyses, and supporting materials.

> **Research scope.** The repository currently includes experiments built around the PaySim mobile-money transaction dataset. Separate investigations of temporal financial-network aggregation and spectral stability should be documented as a distinct experimental track, with their own data description, procedures, and results.

## Research recognition

**Laureate, Second Degree (II Degree Laureate)** — scientific conference award.

The award recognizes the research work presented at the conference. The official diploma is available here:

[View the award diploma (PDF)](Диплом%20лауреата.pdf)

## Research question

To what extent can graph structure and spectral representations reveal anomalous patterns in financial transaction networks, and how do global graph-based approaches compare with local message-passing models?

The work explores the complementarity of structural graph analysis and graph neural networks. Particular attention is given to the distinction between isolated fraud-related structures and mixed connected components in which fraudulent and legitimate participants coexist.

## Research directions

### 1. Graph construction and structural analysis

- Representing financial transactions as directed sender–recipient relations.
- Aggregating repeated transactions between account pairs.
- Constructing sparse graph representations for large transaction networks.
- Identifying connected components and characterizing their class composition.
- Examining mixed components containing both fraud-associated and legitimate accounts.

### 2. Spectral graph methods

- Constructing adjacency and normalized graph Laplacian matrices.
- Computing selected eigenvalues and eigenvectors of sparse Laplacian operators.
- Exploring spectral embeddings and clustering.
- Investigating whether global structural information can support the identification of anomalous groups.

### 3. Graph neural networks

The implementation explores spatial message-passing architectures, including:

- Graph Convolutional Networks (GCN);
- GraphSAGE.

Node-level features include incoming and outgoing transaction counts, aggregated transaction volumes, mean transaction amounts, total degree, and net transaction flow.

### 4. Evaluation

The experimental code includes node-level classification and evaluation with standard metrics:

- Precision;
- Recall;
- F1-score;
- Accuracy;
- ROC-AUC.

The evaluation protocol and sampling strategy should be considered when interpreting these metrics. In particular, balanced sampling of nodes from mixed components changes the class distribution relative to the original network.

## Related research extension: Temporal aggregation and network stability

A complementary line of investigation examined how temporal aggregation affects the structural and spectral assessment of financial networks.

The empirical analysis covered the period **2010-11-08 to 2016-01-25** and included:

| Dataset characteristic | Value |
|---|---:|
| Network nodes | 5,881 |
| Observations | 35,592 |
| Unique dates | 1,769 |
| Network snapshots | 58 |

The temporal-resolution analysis considered window sizes of 30, 90, and 180 days, yielding 64, 22, and 11 windows, respectively.

The experiments compared the stability of network characteristics under alternative temporal aggregation schemes. Within the investigated configurations, cumulative windows produced more stable estimates, whereas rolling windows exhibited greater variation. Additional analyses examined the consistency of centrality rankings using top-20 Jaccard similarity and Spearman rank correlations.

**Interpretation.** These observations indicate that the choice of temporal aggregation can materially affect the structural representation used for network analysis. They should be interpreted within the tested dataset and windowing procedures, rather than as a universal property of financial networks.

**Reproducibility note.** This temporal-analysis track is distinct from the PaySim fraud-detection scripts documented below. Its data-processing code, configuration, metric definitions, and complete numerical results should be added as a separate notebook or module before treating this repository as a fully reproducible implementation of the temporal experiments.

## Experimental implementation

The current PaySim implementation includes the following stages:

1. Transaction data loading and aggregation.
2. Identification of accounts participating in fraud-labelled transactions.
3. Construction of graph representations.
4. Connected-component analysis.
5. Identification and characterization of mixed components.
6. Feature engineering for account-level representations.
7. Training of GCN and GraphSAGE models.
8. Comparative evaluation of node classification performance.

### Code map

| File | Purpose |
|---|---|
| `Method1.py` | Spectral analysis, Laplacian eigenvectors, anomaly scoring, and clustering experiments |
| `Method2.py` | Graph construction, node features, and graph neural network experiments |
| `newtry.py` | Connected-component and fraud-structure analysis |
| `spectralFinal.py` | Analysis of mixed components and GCN/GraphSAGE experiments |
| `figures/` | Visualizations of graph components and transaction structures |
| `top5_components.GEXF` | Exported graph representation for network visualization |
| `Сравнение ... .pdf` | Research manuscript |
| `Сравнение ... .docx` | Editable manuscript source |

## Dataset

The PaySim experiments use the publicly available synthetic mobile-money transaction dataset.

Source: [PaySim — Kaggle](https://www.kaggle.com/datasets/ealaxi/paysim1)

Download the dataset and place the file `PS_20174392719_1491204439457_log.csv` in the project root.

The dataset is not redistributed in this repository.

## Technologies

- **Python**
- **NumPy, pandas, SciPy**
- **NetworkX**
- **scikit-learn**
- **PyTorch**
- **PyTorch Geometric**

## Running the experiments

Install the required packages:

```bash
pip install numpy pandas scipy networkx scikit-learn torch torch-geometric
```

Place the PaySim CSV file in the repository root and execute the desired script:

```bash
python newtry.py
python Method1.py
python Method2.py
python spectralFinal.py
```

The scripts represent different experimental stages and are not a single sequential pipeline. Their outputs may depend on the selected data subset, sampling configuration, random seed, and installed package versions.

## Research manuscript

**Сравнение спектральных и пространственных методов графовой обработки транзакций между физическими лицами для выявления аномальных паттернов**

- [Read the manuscript (PDF)](Сравнение%20спектральных%20и%20пространственных%20методов%20графовой%20обработки%20транзакций.pdf)
- [Editable manuscript (DOCX)](Сравнение%20спектральных%20и%20пространственных%20методов%20графовой%20обработки%20транзакций.docx)

## Limitations and reproducibility

- PaySim is a synthetic dataset; findings should not be interpreted as direct evidence of performance on real banking systems.
- Fraud-associated account labels are derived from participation in fraud-labelled transactions; this operational definition does not necessarily establish that every connected participant is independently fraudulent.
- Balanced sampling of nodes from mixed components changes the natural class prevalence.
- A random node-level split in a graph does not constitute an independent network or temporal holdout when message passing can use edges involving nodes from different splits.
- Reported metrics should be accompanied by the exact dataset subset, split strategy, random seeds, and model configuration.
- The scripts are research prototypes; further work is needed to consolidate the pipeline, externalize configuration, and automate result logging.

## Citation

Citation metadata is provided in [CITATION.cff](CITATION.cff).

## Author

**Alisa Bidziura**  
Undergraduate researcher in graph analysis, machine learning, and software engineering.

[GitHub profile](https://github.com/AlisaBidziura)
