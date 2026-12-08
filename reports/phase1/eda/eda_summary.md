# Jigsaw EDA

Official training contains 159,571 rows and 16,225 have at least one positive label. The training corpus has 242,688 distinct model tokens before the development split. This count is descriptive. The production vocabulary and TF-IDF are fitted on the 127,656 training rows only. The 31,915 validation rows have 95.08% token coverage at vocabulary capacity 20,000.

At 128 tokens, official-train truncation rates are all 16.54%, toxic 9.76%, severe_toxic 12.23%, obscene 9.08%, threat 8.16%, insult 8.32%, identity_hate 10.25%. Phase 1 retains 128 as the fixed first-run budget. The longer tail and label-specific rates are tracked in the error analysis before any later sequence length experiment.

Official test contains 153,164 rows. Of these, 63,978 have binary annotations and 89,186 are marked with six -1 sentinels. There are 0 exact train/test text overlaps. Future official scoring should use only binary-labeled test rows. A duplicate-exclusion sensitivity analysis should be reported separately if a broader overlap definition is used.

Exact duplicates form 0 groups with 0 conflicts. NFKC, casefold and whitespace normalization finds 235 groups with 41 conflicts. The bounded MinHash LSH audit found 60,071 near-duplicate pairs with normalized character 5-gram Jaccard at least 0.85; 446 have different label vectors. Approximate search excludes strings under 20 normalized characters, indexes one representative per normalized text, and caps buckets and candidate lists. Counts are lower bounds, and no near duplicates were removed.

Iterative multilabel stratification uses the union of positive labels in each exact group and targets 80/20 across groups. It cannot simultaneously guarantee exact row counts and per-label quotas when group sizes vary. The realized validation fraction is 20.001%. There are zero shared sample IDs or exact groups, with 20,133 detected near pairs across splits and 71 shared normalized strings across splits. See the split label table for realized rare-label support and the separate near-duplicate review sample.

The official test is reserved for a later phase and has no model predictions or evaluation here.

## Label distributions

- [Exact label combinations](label_combinations.csv)
- [Number of positive labels per sample](positive_labels_per_sample.csv)
- [Train and validation label counts](split_label_distribution.csv)
- [Pairwise co-occurrence](label_cooccurrence.csv) and [conditional proportions](label_conditional.csv)
