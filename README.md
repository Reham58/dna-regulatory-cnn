# dna-regulatory-cnn

Promoters are GC-rich, so counting nucleotides gets you most of the way: 4-mer counts into logistic regression reach AUROC 0.8984 on held-out sequences, knowing how often each 4-mer occurs and nothing at all about where. What I wanted to know was whether a convolutional network learns anything the 4-mer counts miss. It does - 0.9662 on the same sequences - and that gap is what makes the motif analysis worth running.

Saliency, motif matching against JASPAR, and the language model comparison are not built yet.

## Data

`human_nontata_promoters` from [genomic_benchmarks](https://github.com/ML-Bioinfo-CEITEC/genomic_benchmarks), version 0. Non-TATA promoters are the harder set on purpose: give a model TATA-box promoters and it can learn one obvious motif and stop.

| | Train | Test | Total |
| --- | --- | --- | --- |
| Promoter | 14,742 | 4,915 | 19,657 |
| Non-promoter | 12,355 | 4,119 | 16,474 |
| **Total** | **27,097** | **9,034** | **36,131** |

All sequences are 251 bp, so nothing needs padding or truncating.

**Which integer names the promoter class is not stable, so I derive it rather than assume it, and so should anyone using this.** Two separate downloads of version 0 during this project produced opposite label-to-class mappings - an earlier run of `baseline.ipynb` resolved the promoter class to label 1 where the current one resolves it to label 0 - the integer a class receives is an artefact of how the loader enumerates the class folders. Getting it backwards inverts everything downstream: AUROC reads as 1 - AUROC, attribution points at the wrong class, and the motif analysis credits promoter features to the background, none of it raising an error. Matching class counts against `genomic_benchmarks.data_check.info` does not settle it either, because that identifies which class is larger rather than which integer names it. What is stable is the biology: these are CpG-island promoters and they are GC-rich, so both promoter notebooks measure GC content at load time and assert the result before anything trains.

**The classes are mildly imbalanced, 54.4% promoter to 45.6%, identically in both splits.** A model that always answers "promoter" scores 54.4% accuracy, which is the floor any accuracy figure has to be read against and the reason everything here is reported as AUROC.

**The file is ordered by class** - one class in full, then the other, with the switch at index 14,742 of the training split. A split that does not shuffle will train and test on different classes, so `shuffle=True` is load-bearing rather than boilerplate.

**Mean GC content is 0.627 in promoters against 0.480 in non-promoters**, measured with `gc_content` from [bioseq-toolkit](https://github.com/Reham58/bioseq-toolkit) on a seeded random sample of 1,500 of each, and 0.617 against 0.480 when measured again in `cnn.ipynb`. That is a gap of 14.7 points on the first measurement and 13.7 on the second, and it is the composition signal available to any model - which is why the k-mer baseline rather than chance is the bar the network has to clear.

## Results

`figures/roc_comparison.png`. Both models on the same held-out test set, 9,034 sequences used once.

| Model | Test AUROC | Also measured |
| --- | --- | --- |
| 4-mer counts + logistic regression | 0.8984 | 0.898 +/- 0.002 by 5-fold CV on train |
| **1D CNN** | **0.9662** | best validation AUROC 0.9658 |
| Fine-tuned DNA language model | - | not yet trained |

The CNN gains +0.0678 AUROC, which understates it at this end of the scale: error falls from 0.1016 to 0.0338, so it closes **66.7% of the headroom the baseline left**.

Validation 0.9658 against test 0.9662 is a difference of 0.0004. Early stopping chose epoch 22 from validation data alone and the test set agreed almost exactly, so the stopping rule generalised rather than fitting the validation split.

The baseline is confirmed twice over - 0.898 by cross-validation inside train and 0.8984 on the held-out test set. The cross-validated figure is printed to three decimals, so the most that can be said is that the two agree within that precision; quoting a four-decimal difference between them would be reading precision the output does not carry. Fold scores were 0.899, 0.899, 0.898, 0.895, 0.902, with `StandardScaler` inside the pipeline so each fold's scaling is fitted on its own training portion rather than on the data it is scored against.

A CNN landing at 0.90 would have demonstrated nothing a counting table could not do. At 0.9662 it is using something 4-mer counts do not carry.

**What that something is remains open, and nothing here settles it.** The obvious reading is that the network has learned position - where a motif sits rather than only how often it occurs - but the architecture offers at least two other routes to the same gain. Filters of width 15 span longer words than 4-mers, so the model may simply be counting 6- or 8-mers the baseline never sees. And the non-linearity lets it combine counts multiplicatively, where logistic regression can only add them. Either would beat the baseline without using position at all.

Separating these needs controls I have not run: k-mer baselines at k = 6 and 8 to see how much of the gap longer words alone close, and a position-shuffled control that preserves composition exactly while destroying order. If the CNN's advantage survives the shuffle, it is positional; if it does not, it was composition in a longer window. That test, and the saliency and motif work below, is what would license the word.

### How the network was trained

`Conv1d(4, 64, width 15)` + ReLU + MaxPool(4), then `Conv1d(64, 128, width 7)` + ReLU, global max pool, dropout 0.3, linear to one logit. **61,505 parameters.** Width 15 is a biological choice rather than a tuned hyperparameter - real transcription factor motifs are roughly that long - and the same filter applies at every position, so a motif learned at base 40 is detected at base 200 without being learned twice.

Adam at 1e-3, `BCEWithLogitsLoss`, batch size 64, early stopping on validation AUROC with patience 5. The validation set is a stratified 10% carved out of train, 24,387 against 2,710, so the test set took part in no decision at all. Training ran 28 epochs in about 100 seconds on a T4 and stopped at epoch 27; the weights from epoch 22 were reloaded before evaluation.

Train loss fell from 0.4895 to 0.0300 while validation AUROC flattened after epoch 16, so the model overfits by the end and the early stopping is doing real work rather than decorating the loop. The trained weights are committed as `models/best.pt` at 243 KB, which is 61,505 float32 parameters and a little overhead, so the test figure can be reproduced without retraining.

### One sequence in 36,131 stopped the pipeline

Scoring the baseline on the test set happens in `cnn.ipynb`, not `baseline.ipynb`, and that is where this surfaced. `bioseq.count_kmers` rejects anything outside ACGT. The training split contains no `N`, so the baseline never met one; the test split contains exactly one sequence that does, and scoring it raised `ValueError` the first time the baseline touched test data.

I fixed it with a local counter that skips the windows containing `N`, which matches how `one_hot` already represents `N` as a column of zeros - both models then treat it the same way and the comparison stays fair. Adding `N` to the toolkit's alphabet would have been the wrong repair: refusing input it cannot interpret is correct behaviour for a sequence library, so the limitation is documented in bioseq-toolkit rather than patched away because one pipeline found it inconvenient.

## What comes next

- Saliency maps: gradient of the output with respect to each input base, for correctly and incorrectly classified sequences.
- First-layer filters converted to position weight matrices and matched against JASPAR CORE vertebrates with Tomtom, reporting significant matches with their q-values.
- The TATA-binding protein motif, JASPAR MA0108, checked explicitly among those matches. The training set is non-TATA promoters by annotation, so a TATA-like filter turning up here would be a finding rather than an artefact of the labels.
- Whether the motifs the network relies on also track inter-individual variability in expression. That question is begun in the pilot below with a known motif rather than a model-derived one.

## Expression variability and the TATA box

A pilot carried out alongside this project, and the preliminary work behind my doctoral proposal. Notebook `notebooks/variability_and_tata.ipynb`, figure `figures/mean_variance.png`.

### Background

Einarsson et al. (2022, eLife 11:e80943) found that promoter sequence and architecture largely determine expression variability across individuals, using CAGE across 108 lymphoblastoid cell lines from two African populations. TATA-box presence - TBP binding sites - was the strongest predictive feature of high promoter variability in that study, with high observed/expected CpG ratio the strongest predictor of low variability. The TATA box is also a standard component of strong synthetic promoters, so if both hold, engineering a promoter for potency may also be selecting for inconsistency between the people who receive it.

I tested the first half of that in a different setting: bulk RNA-seq rather than CAGE, a different tissue, a different population, and seven times the donors. It is not a replication.

### Method

GTEx v8, Muscle - Skeletal, **803 donors**, 56,200 genes.

Genes with mean log2(TPM+1) above 1 were kept, leaving 13,032. Per-gene variance across donors was corrected for the mean-variance trend by subtracting a running median fitted over 50 equal-count expression bins. I took the 500 most and 500 least variable autosomal genes by that residual, extracted 1,000 bp upstream to 500 bp downstream of each transcription start site from GRCh38, reverse-complemented the minus-strand genes, and scanned for the TATAWAWR consensus at -40 to -20 relative to the TSS. Annotation is Ensembl 88, equivalent to GENCODE v26.

### The mean-variance trap

Variance depends on expression level, because a gene expressed near zero cannot vary much. Across all 54,038 expressed genes, mean and log-variance correlate at **Spearman rho 0.960** - ranking genes by variance is very nearly ranking them by expression. After the `mean > 1` filter that falls to **0.067**. Without the filter this analysis would have measured expression level and called it variability.

### Reproducibility

I split the donors into two random halves of 401 and 402, recomputed the residual variability ranking independently in each, and compared them: **Spearman rho 0.984** across 12,988 shared genes. The ranking is a property of the genes rather than of which donors happened to be sampled.

It does not establish robustness to anything the two halves share - the same tissue, study, sequencing pipeline and technical covariates. That would need an independent cohort.

### Result

| | TATA | no TATA | % with TATA |
| --- | --- | --- | --- |
| High variability | 22 | 478 | 4.4% |
| Low variability | 2 | 498 | 0.4% |

**Odds ratio 11.4, Fisher exact p = 3.0e-05, 95% CI 2.8 to 100.9.** The point estimate and the interval both come from the conditional maximum likelihood estimator, `scipy.stats.contingency.odds_ratio`; the sample odds ratio from `fisher_exact` is 11.46, and quoting that figure beside a conditional interval would be mixing two estimators. A permutation test over 10,000 label shuffles never reproduced the observed 4.0 percentage-point difference (p < 1e-4).

The interval is wide because the counts are small, so the defensible claim is an enrichment of **at least about 2.8-fold** - the interval's lower bound - rather than elevenfold.

A TATAWAWR match turns up in 28 bases of random sequence about 0.26% of the time. Low-variability promoters sit at 0.4%, indistinguishable from chance; high-variability promoters carry roughly seventeen times the chance rate.

### The enrichment is positional

A functional TATA box sits 25 to 35 bases upstream of the TSS. Repeating the scan elsewhere:

| Window relative to TSS | High | Low |
| --- | --- | --- |
| **-40 to -20** | **22** | **2** |
| -200 to -180 | 4 | 1 |
| -400 to -380 | 3 | 0 |
| +200 to +220 | 1 | 1 |

The signal sits where a functional TATA box belongs. Elsewhere it falls close to background rather than to it: chance is about 1.3 hits per group per window, and the low group matches that in every control while the high group runs two to three times above it upstream - 7 against 1 across the two upstream controls combined. That residual is small beside 22 against 2, but it is not nothing and the table shows it. A general difference in sequence composition between the two gene sets would have shown up in every window, and it does not.

I validated the scan first on synthetic promoters with a planted effect, 40% against 15%, recovering an odds ratio of 4.81 - a method that cannot find a planted signal is not evidence of anything when it finds none.

### Limitations

**Donor state at death.** The most variable genes are dominated by acute-phase and inflammatory genes (SAA1, SAA2, SLPI, MMP3), muscle fibre-type genes (ACTN3, MYL3, CSRP3) and stress-response genes (ANKRD1, CHAC1, PDK4). A substantial part of this variability plausibly reflects circumstances of death and ischaemic time rather than stable regulatory differences between individuals. GTEx records both, and bringing them in is the obvious next step.

**Sex chromosomes were excluded** from the extremes. Before that, the most variable gene was RPS4Y1 on chromosome Y, whose variance is entirely donor sex.

**Copy number was not controlled.** GSTM1, second in the autosomal high-variability list, has a common whole-gene deletion, so its variability is copy number rather than promoter activity.

**The trend line is clamped at the top of the expression range.** The running median is fitted over quantile bins, and `np.interp` holds the last bin's value for anything above its centre - so the most highly expressed genes, above roughly mean 12, are detrended against that final centre rather than against a fitted local trend. It affects a small number of genes and none of the reported extremes, but it is a real edge in the detrending rather than a clean fit across the whole range.

**One tissue, one cohort, one consensus definition.** TATAWAWR and the -40 to -20 window are conventional choices and I have not tested the result against alternatives.

## How to run it

```bash
conda env create -f environment.yml
conda activate dna-regulatory-cnn
jupyter lab notebooks/
```

**`baseline.ipynb` and `cnn.ipynb` are self-contained.** Each installs `genomic-benchmarks`, downloads the dataset, clones `bioseq-toolkit` into the working directory and puts it on `sys.path`. `cnn.ipynb` expects a GPU; on a T4 the training loop takes about 100 seconds.

**`variability_and_tata.ipynb` needs two reference files that are not in this repository**, because together they come to about 930 MB. Both are Ensembl release 88, equivalent to GENCODE v26 and so matching GTEx v8 - all 13,032 filtered GTEx gene IDs resolved against it, version suffixes included. They go in `~/Documents/refdata/`, which is the path the notebook expects:

| File | Size on disk | Ensembl FTP directory (release-88) |
| --- | --- | --- |
| `Homo_sapiens.GRCh38.88.gtf.gz` | 46,157,774 bytes | `pub/release-88/gtf/homo_sapiens/` |
| `Homo_sapiens.GRCh38.dna.primary_assembly.fa.gz` | 881,214,344 bytes | `pub/release-88/fasta/homo_sapiens/dna/` |

Check the genome arrived complete before using it, because a truncated download fails late and confusingly:

```bash
gzip -t Homo_sapiens.GRCh38.dna.primary_assembly.fa.gz   # silence means intact
```

The GTEx expression matrix is downloaded by the notebook from its URL rather than stored here.

## Status

- [x] Repository, dataset characterisation, k-mer baseline
- [x] GTEx expression-variability pilot and the TATA-box test
- [x] One-hot encoding, the 1D CNN, training, and evaluation against the baseline
- [ ] k-mer baselines at k = 6 and 8, and a position-shuffled control
- [ ] Saliency and motif matching
- [ ] Language model comparison
- [ ] v1.0

## License

MIT
