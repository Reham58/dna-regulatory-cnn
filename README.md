# dna-regulatory-cnn

Building a 1D convolutional network to classify promoter sequences from raw DNA, benchmarked against a k-mer baseline, with its learned filters matched against real transcription factor motifs. The baseline, the network and a GTEx expression-variability pilot are complete; saliency, motif matching and the language model are not.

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

**Mean GC content is 0.631 in promoters against 0.483 in non-promoters**, from an unseeded random sample of 1,500 of each - re-running gives 0.628 against 0.479, the same 15-point gap - measured with `gc_content` from [bioseq-toolkit](https://github.com/Reham58/bioseq-toolkit). That 14-point gap is the composition signal available to any model, and it is the reason the k-mer baseline below is the bar the network has to clear: beating 50% here is trivial, beating counted k-mers is not.

## Method

*The design in full. The Status list below records what is built: the k-mer baseline and the variability pilot are done, the network is not.*

Three models, in increasing complexity, each compared on the same held-out test set:

1. **Baseline** - overlapping 4-mer counts (256 features) into logistic regression. The k-mer counter is from https://github.com/Reham58/bioseq-toolkit
2. **CNN** - one-hot encoding to four channels, then `Conv1d(4 -> 64, width 15)` + ReLU + MaxPool + `Conv1d(64 -> 128, width 7)` + ReLU + global max pool + dropout + linear. Filter width 15 is chosen to match the length of real transcription factor motifs.
3. **Fine-tuned DNA language model** - a pretrained nucleotide transformer adapted to the same task.

Evaluation is AUROC on a test set touched once, after all architecture and early-stopping decisions were made on a separate validation split.

## Results

`figures/roc_comparison.png`. Both models on the same held-out test set, 9,034 sequences touched once.

| Model | Test AUROC | Also measured |
| --- | --- | --- |
| 4-mer counts + logistic regression | 0.8984 | 0.899 +/- 0.002 by 5-fold CV on train |
| **1D CNN** | **0.9662** | best validation AUROC 0.9658 |
| Fine-tuned DNA language model | - | not yet trained |

**The CNN gains +0.0678 AUROC over the baseline, closing 66.7% of the headroom the baseline left** - error falls from 0.1016 to 0.0338. At this end of the scale the raw difference understates it, which is why the error reduction is quoted alongside.

**Validation 0.9658 against test 0.9662, a difference of 0.0004.** Early stopping selected epoch 22 using validation data alone and the test set agreed almost exactly, so the stopping decision generalised rather than fitting the validation split.

**The baseline is confirmed twice.** 0.899 by cross-validation within train and 0.8984 on the held-out test set - two different protocols agreeing to 0.0006.

Fold scores: 0.896, 0.900, 0.898, 0.899, 0.902. `StratifiedKFold(5, shuffle=True, random_state=0)`, with `StandardScaler` inside the pipeline so that each fold's scaling is fitted on its training portion only and never on the data it is scored against.

**The test split has not been touched.** This figure is cross-validated within the training data; the 9,034 test sequences are reserved for a single evaluation once all architecture and early-stopping decisions are made.

**0.899 was the bar, and the network cleared it.** Close to 90% separability is available from base composition alone, with every trace of positional information discarded: the baseline knows how often each 4-mer occurs and nothing whatever about where it occurs. A CNN landing at 0.90 would have demonstrated nothing a counting table could not do. At 0.9662 it has learned something positional, which is what makes the motif analysis below worth running.

### How the network was trained

`Conv1d(4, 64, width 15)` + ReLU + MaxPool(4), then `Conv1d(64, 128, width 7)` + ReLU, global max pool, dropout 0.3, linear to one logit. **61,505 parameters.** Kernel width 15 is a biological choice rather than a tuned hyperparameter: real transcription factor motifs are roughly that long.

Adam at 1e-3, `BCEWithLogitsLoss`, batch size 64, early stopping on validation AUROC with patience 5. The validation set is a stratified 10% carved out of the training split - 24,387 train against 2,710 validation - so the test set took part in no decision. Training ran 28 epochs in about 100 seconds on a T4 and stopped at epoch 27, with the best weights from epoch 22 reloaded before evaluation.

Train loss fell from 0.4895 to 0.0300 while validation AUROC flattened after epoch 16, so the model is overfitting by the end and the early stopping is doing real work rather than decorating the loop.

### One sequence in 36,131 stopped the pipeline

`bioseq.count_kmers` rejects any character outside ACGT. The training split contains no `N` and the original baseline never met one; **the test split contains exactly one sequence with an `N`**, which raised `ValueError` the first time the baseline was scored on test.

The fix was a local counter that skips the windows containing `N`, matching how `one_hot` already represents `N` as a column of zeros - so both models treat it the same way and the comparison stays fair. Adding `N` to the toolkit's valid alphabet would have been the wrong repair: refusing input it cannot interpret is correct behaviour for a sequence library, and that limitation is documented in bioseq-toolkit rather than patched away.

## Interpretation

- Saliency maps: gradient of the output with respect to each input base, for correctly and incorrectly classified sequences.
- First-layer filters converted to position weight matrices and matched against JASPAR CORE vertebrates using Tomtom (MEME Suite). Significant matches, if any, are reported with their q-values.
- The TATA-binding protein motif (JASPAR MA0108) is checked explicitly among those matches. The training set is non-TATA promoters by annotation, so a TATA-like filter appearing here would be a finding rather than an artefact of the labels.
- Which motifs the network recovers is the input to a separate question: whether those same sequence features track inter-individual variability in expression, measured per gene across donors in GTEx. That question is begun in the pilot below, using a known motif (the TATA box) rather than motifs derived from this model; this repository's main line establishes which motifs the model relies on.

## Expression variability and the TATA box

A pilot analysis carried out alongside this project, and the preliminary work behind my doctoral proposal. Notebook: `notebooks/variability_and_tata.ipynb`. Figure: `figures/mean_variance.png`.

### Background

Einarsson et al. (2022, eLife 11:e80943) showed that promoter sequence and architecture largely determine expression variability across individuals, using CAGE across 108 lymphoblastoid cell lines from two African populations. In that study, TATA-box presence (TBP binding sites) was the strongest predictive feature of high promoter variability, with high observed/expected CpG ratio the strongest predictor of low variability. The TATA box is also a standard component of strong synthetic promoters - so if both hold, engineering promoters for potency may also be selecting for inconsistency between individuals.

This tests the first half of that question in an independent setting: a different assay (bulk RNA-seq rather than CAGE), a different tissue, a different population, and seven times the donors. It is not a replication.

### Method

GTEx v8, Muscle - Skeletal, **803 donors**, 56,200 genes.

Genes with mean log2(TPM+1) above 1 were retained (13,032). Per-gene variance across donors was corrected for the mean-variance trend by subtracting a running median fitted over 50 equal-count expression bins. The 500 most and 500 least variable autosomal genes by this residual were taken, and 1,000 bp upstream to 500 bp downstream of each transcription start site was extracted from GRCh38, reverse-complemented for genes on the minus strand. Promoters were scanned for the TATAWAWR consensus at -40 to -20 relative to the TSS. Annotation: Ensembl 88, equivalent to GENCODE v26.

### The mean-variance trap

Variance depends on expression level: a gene expressed near zero cannot vary much. Across all 54,038 expressed genes, mean and log-variance correlate at **Spearman rho 0.960** - ranking genes by variance is very nearly the same operation as ranking them by expression. After the `mean > 1` filter this falls to **0.067**. Without the filter the analysis would measure expression level, not variability.

### Reproducibility

Donors were split into two random halves of 401 and 402, the residual variability ranking recomputed independently in each, and the two compared: **Spearman rho = 0.984** across 12,988 shared genes. The ranking is a property of the genes rather than of which donors were sampled.

This does not establish robustness to anything the two halves share - the same tissue, study and sequencing pipeline, and the same technical covariates. That would need an independent cohort.

### Result

| | TATA | no TATA | % with TATA |
| --- | --- | --- | --- |
| High variability | 22 | 478 | 4.4% |
| Low variability | 2 | 498 | 0.4% |

**Odds ratio 11.5, Fisher exact p = 3.0e-05, 95% CI 2.8 to 100.9.** A permutation test over 10,000 label shuffles never reproduced the observed 4.0 percentage-point difference (p < 1e-4).

The interval is wide because the counts are small. The defensible claim is an enrichment of **at least about 2.8-fold**, the interval's lower bound, not elevenfold.

A TATAWAWR match occurs in 28 bases of random sequence about 0.26% of the time. Low-variability promoters sit at 0.4%, indistinguishable from chance; high-variability promoters carry roughly seventeen times that.

### The enrichment is positional

A functional TATA box sits 25 to 35 bases upstream of the TSS. Repeating the scan at other offsets:

| Window relative to TSS | High | Low |
| --- | --- | --- |
| **-40 to -20** | **22** | **2** |
| -200 to -180 | 4 | 1 |
| -400 to -380 | 3 | 0 |
| +200 to +220 | 1 | 1 |

The signal is concentrated where a functional TATA box belongs and falls to background elsewhere. A general difference in sequence composition between the two gene sets would have appeared in every window; it does not.

The scan was first validated on synthetic promoters with a planted effect (40% against 15%), recovering an odds ratio of 4.81 - a method that cannot find a planted signal is not evidence of anything when it finds none.

### Limitations, stated plainly

**Donor state at death.** The most variable genes are dominated by acute-phase and inflammatory genes (SAA1, SAA2, SLPI, MMP3), muscle fibre-type genes (ACTN3, MYL3, CSRP3) and stress-response genes (ANKRD1, CHAC1, PDK4). A substantial part of the measured variability plausibly reflects circumstances of death and ischaemic time rather than stable regulatory differences between individuals. GTEx records both, and incorporating them is the obvious next step.

**Sex chromosomes were excluded** from the extremes. Before that, the most variable gene was RPS4Y1 on chromosome Y, whose variance is entirely donor sex.

**Copy number was not controlled.** GSTM1, third in the high-variability list, has a common whole-gene deletion; its variability is copy number rather than promoter activity.

**One tissue, one cohort, one consensus definition.** The TATAWAWR pattern and the -40 to -20 window are conventional choices, and the result has not been tested against alternatives.

## How to run it

```bash
conda env create -f environment.yml
conda activate dna-regulatory-cnn
jupyter lab notebooks/
```

**`baseline.ipynb` is self-contained.** It installs `genomic-benchmarks`, downloads
the dataset itself, then clones `bioseq-toolkit` into the working directory and puts
it on `sys.path`. Nothing needs to be fetched by hand.

**`variability_and_tata.ipynb` needs two reference files that are not in this
repository**, because together they are about 930 MB. Both are Ensembl release 88,
equivalent to GENCODE v26, which is the annotation GTEx v8 uses: all 13,032
filtered GTEx gene IDs resolved against it, version suffixes included.
Put both in `~/Documents/refdata/`, which is the path the notebook expects:

| File | Size on disk | Ensembl FTP directory (release-88) |
| --- | --- | --- |
| `Homo_sapiens.GRCh38.88.gtf.gz` | 46,157,774 bytes | `pub/release-88/gtf/homo_sapiens/` |
| `Homo_sapiens.GRCh38.dna.primary_assembly.fa.gz` | 881,214,344 bytes | `pub/release-88/fasta/homo_sapiens/dna/` |

Check the genome transferred completely before using it - a truncated download
fails late and confusingly:

```bash
gzip -t Homo_sapiens.GRCh38.dna.primary_assembly.fa.gz   # silence means intact
```

The GTEx expression matrix is downloaded by the notebook from its URL and is not
stored locally.

## Status

- [x] Repository, dataset characterisation, k-mer baseline
- [x] GTEx expression-variability pilot and the TATA-box test
- [x] One-hot encoding, the 1D CNN, training and evaluation against the baseline
- [ ] Saliency and motif matching
- [ ] Language model comparison
- [ ] v1.0

## License

MIT
