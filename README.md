# HiNoS

This is the PyTorch implementation of HiNoS.

## Requirements

Conda environment:

- Python 3.7.12
- PyTorch 1.13.1
- CUDA 11.7 
- NumPy 1.16.4
- SciPy 1.5.2
- NetworkX 2.5.1
- tqdm 4.41.1


## Prepare

To run the code, you need to prepare the datasets and pre-trained node embeddings.

#### For Datasets

You can download the datasets from [Data4TGC](https://github.com/MGitHubL/Data4TGC) and create a `dataset` folder in the project root.

Each dataset should be placed in a separate folder:

```text
dataset/
`-- school/
    |-- school.txt
    `-- node2label.txt
```

The temporal edge file `<dataset>.txt` should contain one interaction per line:

```text
source_node target_node timestamp
```

The label file `node2label.txt` should contain one node label per line:

```text
node_id label_id
```

Node IDs should be consecutive integers starting from `0`.

#### For Pre-Training

Run `pretrain/pretrain.py` from the project root to generate the initial node embeddings:


#### For Training

After generating `<dataset>_feature.emb`, run `main.py` from the project root:

```bash
python main.py --dataset school
```


```bash
python main.py --dataset school --device cuda  --eta 0 --lambda_ncut 0.5 --lambda_orth 100
python main.py --dataset dblp --device cuda  --eta 0.5 --lambda_ncut 0.5 --lambda_orth 100
python main.py --dataset patent --device cuda  --eta 0.5 --lambda_ncut 0.5 --lambda_orth 500
python main.py --dataset arXivAI --device cuda  --eta 0.5 --lambda_ncut 0.5 --lambda_orth 500
python main.py --dataset arXivCS --device cuda  --eta 0.5 --lambda_ncut 0.5 --lambda_orth 500

```

During the first run, HiNoS constructs the time-aware sparsified graph and the propagation matrix. They are cached in `cache/<dataset>/` and reused by later runs with the same configuration.

The final node embeddings are stored in:

```text
emb/<dataset>/<dataset>_TGC_lapla_<epoch>.emb
```

For example, the default `school` run stores its embeddings at:

```text
emb/school/school_TGC_lapla_100.emb
```

## Run

The following command runs HiNoS with the default settings:

```bash
python main.py --dataset school --device auto --epoch 100
```

Common training arguments include:

| Argument | Default | Description |
| --- | ---: | --- |
| `--dataset` | `school` | Dataset folder and file prefix |
| `--device` | `auto` | Device selection: `auto`, `cpu`, or `cuda` |
| `--epoch` | `100` | Maximum number of training epochs |
| `--batch_size` | `1024` | Training batch size |
| `--learning_rate` | `1e-4` | Learning rate |
| `--history_length` | `10` | Maximum temporal history length |
| `--num_negative_samples` | `5` | Number of negative samples |
| `--alpha` | `0.2` | Propagation and sparsification parameter |
| `--T` | `8` | Maximum temporal path length |
| `--lambda_rec` | `1.0` | Reconstruction-loss weight |
| `--lambda_ncut` | `0.5` | Normalized-cut-loss weight |
| `--lambda_orth` | `100.0` | Orthogonality-loss weight |
| `--eta` | `0.5` | Balance between embedding and propagation scores |
| `--early_stop_patience` | `3` | Early-stopping patience after epoch 40 |
| `--save_embeddings` | `1` | Whether to save the final node embeddings |

Run `python main.py --help` to view all available arguments.

To train the five datasets sequentially on Linux or macOS, run:

```bash
bash scripts/run_five_datasets.sh
```

The batch script supports environment variables for the Python executable, device, and number of epochs:

```bash
PYTHON_BIN=python DEVICE=cuda EPOCH=100 bash scripts/run_five_datasets.sh
```

## Test

Community-search evaluation is performed automatically after every training epoch. HiNoS evaluates up to 100 fixed query nodes and reports the average `F1`, `NMI`, `JAC`, `TD`, and `TC`.

At the end of training, the best epoch and its metrics are printed:

```text
Final Results:
Best NMI  : ...
Best JAC  : ...
Best TD   : ...
Best TC   : ...
```

There is no separate test command in this repository. To reproduce an evaluation, run `main.py` with the desired dataset, seed, and training parameters.

## Output

After a run, the generated files are organized as follows:

```text
pretrain/
`-- <dataset>_feature.emb

cache/
`-- <dataset>/
    |-- taps_lapla_<config_hash>.npz
    `-- Pi_lapla_<config_hash>.npz

emb/
`-- <dataset>/
    `-- <dataset>_TGC_lapla_<epoch>.emb
```
