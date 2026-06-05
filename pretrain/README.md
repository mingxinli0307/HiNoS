# Pretrain Embeddings

This folder contains node2vec pretraining code and generated node embeddings for HiNoS.

Run pretraining from this folder:

```bash
python pretrain.py --data school
```

The script reads temporal edges from:

```text
../dataset/<dataset>/<dataset>.txt
```

If `<dataset>.edgelist` does not exist, it is generated automatically from the first two columns of the temporal edge file.

Generated embeddings use the filename format:

```text
<dataset>_feature.emb
```

For example:

```text
school_feature.emb
dblp_feature.emb
```

`main.py` uses this directory as the default `--pretrain_emb_dir`.
