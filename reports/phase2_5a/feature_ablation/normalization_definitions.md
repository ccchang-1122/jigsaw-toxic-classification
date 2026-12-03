# Normalization definitions

| ID | Operation |
| --- | --- |
| C-ORIGINAL | Saved historical case-sensitive char analyzer, including historical whitespace normalization |
| C-CASE-SENSITIVE | Exact alias of historical preprocessing because lowercase was already false |
| C-LOWERCASE | Added isolated case control. Refit with sklearn lowercase=True, all other settings unchanged |
| C-NO-PUNCT | Replace each Unicode General Category P character with a space |
| C-NO-REPEAT | Compress runs of 3+ identical, case-sensitive, non-whitespace characters to 2 |
| C-NO-DIGIT | Replace Unicode decimal digits (Nd) with spaces |
| C-NORMALIZE-SPACE | Collapse runs of two or more whitespace characters to one ordinary space, exactly the installed historical char analyzer's rule. Single whitespace and surrounding content stay intact |
| C-ALPHA-ONLY | Keep ASCII English letters and whitespace; replace any other character with a space |

Raw affected counts use string inequality; effective affected counts compare analyzer input after the historical whitespace rule. Summary contains original-label positives affected and separate unaffected results. Numeric and punctuation replacement does not join adjacent words. The perturbations may alter meaning and the suitability of the original labels.

Direct removal uses columns with Unicode P, decimal digit, three identical non-whitespace characters, or any whitespace. Groups may overlap. Both masking and refitting retain original TF-IDF values, without row normalization. The mask preserves the original intercept. Random controls match each group's removed column count, using uniform sampling without replacement for seeds 42, 123 and 2026. They do not match document frequency. Affected rows are those with at least one removed nonzero column in the original feature matrix. Existing Phase 2 folds are used for every run and subset evaluation applies the decisions already chosen out of fold.
