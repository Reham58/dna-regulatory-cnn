# dna-regulatory-cnn

A 1D convolutional network that classifies promoter sequences from raw DNA, benchmarked against a k-mer baseline, with its learned filters matched against real transcription factor motifs.

## The question

Does a CNN trained on promoter / non-promoter labels learn actual transcription factor binding motifs, or does it only learn base composition?

Promoters are GC-rich, so a model that counts nucleotides will already do reasonably well. The test is whether the CNN beats that, and whether its first-layer filters match known motifs in JASPAR.

## Data

`human_nontata_promoters` from [genomic_benchmarks](https://github.com/ML-Bioinfo-CEITEC/genomic_benchmarks), version 0.

Non-TATA promoters are deliberately the harder set: with TATA-box promoters a model can learn one obvious motif and stop.

| | Train | Test | Total |
| --- | --- | --- | --- |
| Promoter (label 1) | 14,742 | 4,915 | 19,657 |
| Non-promoter (label 0) | 12,355 | 4,119 | 16,474 |
| **Total** | **27,097** | **9,034** | **36,131** |

All sequences are 251 bp, so no padding or truncation is needed.

**Label 1 is the promoter class in the data as loaded here - but the mapping is derived, not assumed, and so should yours be.** Two separate downloads of version 0 during this project produced opposite label-to-class mappings, so the integer a class receives is an artefact of how the loader enumerates the class folders and cannot be relied on. Getting it backwards inverts everything downstream: AUROC reads as 1 - AUROC, attribution points at the wrong class, and the motif analysis would credit promoter features to the background, all without raising an error. Matching class counts against `genomic_benchmarks.data_check.info` is not sufficient either - it identifies which class is larger, not which integer names it. What is stable is the biology: these are CpG-island promoters and are GC-rich, so every notebook here identifies the promoter class by measuring GC content at load time and asserting the result before training.

**The classes are mildly imbalanced, 54.4% promoter to 45.6%, identically in both splits.** A model that always answers "promoter" therefore scores 54.4% accuracy, which is the floor any accuracy figure must be read against, and the reason results here are reported as AUROC.

**The file is ordered by class** - one class in full, then the other, with the switch at index 12,355 in the training split. Any split that does not shuffle will train and test on different classes. `StratifiedKFold(shuffle=True)` is load-bearing here, not boilerplate.

**Mean GC content is 0.631 in promoters against 0.483 in non-promoters**, from a random sample of 1,500 of each (seed 0), measured with `gc_content` from [bioseq-toolkit](https://github.com/Reham58/bioseq-toolkit). That 14-point gap is the composition signal available to any model, and it is the reason the k-mer baseline below is the bar the network has to clear: beating 50% here is trivial, beating counted k-mers is not.

## Method

Three models, in increasing complexity, each compared on the same held-out test set:

1. **Baseline** - overlapping 4-mer counts (256 features) into logistic regression. The k-mer counter is from https://github.com/Reham58/bioseq-toolkit
2. **CNN** - one-hot encoding to four channels, then `Conv1d(4 -> 64, width 15)` + ReLU + MaxPool + `Conv1d(64 -> 128, width 7)` + ReLU + global max pool + dropout + linear. Filter width 15 is chosen to match the length of real transcription factor motifs.
3. **Fine-tuned DNA language model** - a pretrained nucleotide transformer adapted to the same task.

Evaluation is AUROC on a test set touched once, after all architecture and early-stopping decisions were made on a separate validation split.

## Results

| Model | AUROC | How measured |
| --- | --- | --- |
| 4-mer counts + logistic regression | **0.899 +/- 0.002** | 5-fold stratified CV on the training split |
| CNN | - | not yet trained |
| Fine-tuned DNA language model | - | not yet trained |

Fold scores: 0.896, 0.900, 0.898, 0.899, 0.902. `StratifiedKFold(5, shuffle=True, random_state=0)`, with `StandardScaler` inside the pipeline so that each fold's scaling is fitted on its training portion only and never on the data it is scored against.

**The test split has not been touched.** This figure is cross-validated within the training data; the 9,034 test sequences are reserved for a single evaluation once all architecture and early-stopping decisions are made.

**0.899 is a high bar, and that is the finding.** Close to 90% separability is available from base composition alone, with every trace of positional information discarded: the model knows how often each 4-mer occurs and nothing whatever about where it occurs. Any claim that the CNN has learned motif structure has to be measured against 0.899 rather than against chance, and a CNN that lands at 0.90 has demonstrated nothing a counting table could not do.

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
