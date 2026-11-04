# Data sources and terms

The MIT license covers project code. It does not relicense biological data,
third-party annotations, the optional GPL native adapter, or publisher templates.

## TCGA and Firehose

Final measurements and grade labels use the Broad GDAC Firehose release of
28 January 2016:

- https://gdac.broadinstitute.org/runs/stddata__2016_01_28/
- https://gdac.broadinstitute.org/runs/analyses__2016_01_28/

The reference cohort was established using the UCSC Xena TCGA legacy hub:
https://tcga.xenahubs.net/download/TCGA.LGG.sampleMap/
Only its pinned sample headers and clinical records are needed by the public
preparation pipeline. Final omics values are taken from Firehose archives.

We acknowledge the TCGA Research Network, participating donors, and contributing
research teams. Source citation guidance:
https://www.cancer.gov/ccg/research/genome-sequencing/tcga/using-tcga-data/citing

## HM450 annotation

Zhou, Laird, and Shen (2017), DOI https://doi.org/10.1093/nar/gkw967.
HM450/hg19 annotation snapshot 20180909:
https://zhouserver.research.chop.edu/InfiniumAnnotation/20180909/HM450/HM450.hg19.manifest.tsv.gz

The pinned SHA-256 is recorded in `experiments/lgg/source-files.json`.
No additional MIT or CC license is asserted for this annotation.

## Distribution

Raw measurements, clinical records, case identifiers, local fitted models,
and individual predictions are not distributed in this repository. Download
them from the original providers under their applicable conditions. Included
results contain aggregate fold metrics, counts, timings, and summaries.
