# dna-regulatory-cnn

A 1D convolutional network that classifies promoter sequences from raw DNA, benchmarked against a k-mer baseline, with its learned filters matched against real transcription factor motifs.

## The question

Does a CNN trained on promoter / non-promoter labels learn actual transcription factor binding motifs, or does it only learn base composition?

Promoters are GC-rich, so a model that counts nucleotides will already do reasonably well. The test is whether the CNN beats that, and whether its first-layer filters match known motifs in JASPAR.

## Data

`human_nontata_promoters` from https://github.com/ML-Bioinfo-CEITEC/genomic_benchmarks

Non-TATA promoters are deliberately the harder set: with TATA-box promoters a model can learn one obvious motif and stop. Sequence counts, lengths and class balance are reported in the first notebook.

## Method

Three models, in increasing complexity, each compared on the same held-out test set:

1. **Baseline** - overlapping 4-mer counts (256 features) into logistic regression. The k-mer counter is from https://github.com/Reham58/bioseq-toolkit
2. **CNN** - one-hot encoding to four channels, then `Conv1d(4 -> 64, width 15)` + ReLU + MaxPool + `Conv1d(64 -> 128, width 7)` + ReLU + global max pool + dropout + linear. Filter width 15 is chosen to match the length of real transcription factor motifs.
3. **Fine-tuned DNA language model** - a pretrained nucleotide transformer adapted to the same task.

Evaluation is AUROC on a test set touched once, after all architecture and early-stopping decisions were made on a separate validation split.

## Interpretation

- Saliency maps: gradient of the output with respect to each input base, for correctly and incorrectly classified sequences.
- First-layer filters converted to position weight matrices and matched against JASPAR CORE vertebrates using Tomtom (MEME Suite). Significant matches, if any, are reported with their q-values.
- The TATA-binding protein motif (JASPAR MA0108) is checked explicitly among those matches. The training set is non-TATA promoters by annotation, so a TATA-like filter appearing here would be a finding rather than an artefact of the labels.
- Which motifs the network recovers is the input to a separate question: whether those same sequence features track inter-individual variability in expression, measured per gene across donors in GTEx. That analysis is not in this repository; this one establishes which motifs the model relies on.

## Status

- [x] Repository, dataset characterisation, k-mer baseline
- [ ] One-hot encoding and CNN
- [ ] Saliency and motif matching
- [ ] Language model comparison
- [ ] v1.0

## License

MIT
