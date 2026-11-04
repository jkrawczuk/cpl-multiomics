# Data preparation

The reference cohort contains 508 unambiguous primary-tumor cases with G2/G3
grades and three matched omics headers in the legacy Xena sources. It is
reconstructed from pinned metadata, compressed matrix prefixes, and clinical
records without downloading the Xena expression matrices.

The final 505 cases are the intersection of that reference cohort with SNP6
CNA coverage and primary-tumor MAF file availability in Firehose. Final grade
labels from the Firehose clinical archive must agree with reference grades.
Patient order is preserved. Identifiers are reconstructed locally.

| Omics | Source features | With >=1 missing value | Constant among complete | Technical exclusions | Final |
| --- | ---: | ---: | ---: | ---: | ---: |
| mRNA | 20,531 | 0 | 309 | 0 | 20,222 |
| Methylation | 485,577 | 115,201 | 0 | 22,563 | 347,813 |
| miRNA | 1,046 | 0 | 193 | 0 | 853 |
| CNA | 24,776 | 0 | 0 | 0 | 24,776 |
| Mutation records | 14,490 | 0 | 35 | 0 | 14,455 |

All final measurements use Firehose 2016-01-28. Expression is
log2(RSEM normalized count + 1); miRNA is log2(gene-level RPM + 1);
methylation uses beta values; CNA uses continuous GISTIC2 gene-level values.
Mutation entries encode at least one recorded somatic variant in a gene.
Zero means no MAF record, and does not establish gene-level assay callability
or verified wild-type status. The source mutation universe includes genes
recorded in any of the 516 source primary cases.

Fixed cohort QC removes incomplete features, exact constants among complete
features, and the documented technical methylation masks. This cohort QC is
distinct from variance/ANOVA selection and training-local standardization.

`source-files.json` pins the public archive URLs and checksums. Preparation
checks source identities, patient matching, labels, and final feature counts.
It writes local manifests and feature-level QC records, and refuses to silently
reuse a dataset prepared by different code. No fitted classifier is needed.

```sh
poetry run python scripts/data/bootstrap.py
poetry run python scripts/data/prepare.py
```

For an existing complete cache, `bootstrap.py --offline` avoids network access.
Downloads can be much slower than model fitting. The source providers must
still serve the pinned files; a checksum mismatch requires investigation.
