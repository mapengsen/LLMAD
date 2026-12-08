# Prompts

This folder holds the generation prompts used in the paper (Supplementary Note 1). Each file is one complete prompt and is passed to `generation/generate.py` with `--prompt`.

| File | Dataset | Task | Sequence length |
| --- | --- | --- | --- |
| `enhancers.txt` | NT (revised) | enhancers | 400 bp |
| `promoter_all.txt` | NT (revised) | promoter_all | 300 bp |
| `H2AFZ.txt` | NT (revised) | H2AFZ | 1000 bp |
| `H3K4me1.txt` | NT (revised) | H3K4me1 | 1000 bp |
| `splice_sites_donors.txt` | NT (revised) | splice_sites_donors | 600 bp |
| `dummy_mouse_enhancers_ensembl.txt` | Genomic Benchmarks | dummy_mouse_enhancers_ensembl | 2337 bp |
| `drosophila_enhancers_stark.txt` | Genomic Benchmarks | drosophila_enhancers_stark | 2116 bp |
| `human_nontata_promoters.txt` | Genomic Benchmarks | human_nontata_promoters | 251 bp |

The file names follow the task folders in `data/NT/` and the archive names in `data/GB/`.

All prompts have the same structure: the expert role and the task, the definition of the two classes, and the requirements for the sequences. They differ mainly in the cell line, the class definitions and the sequence length. The mouse and Drosophila sequences do not have a fixed length, so the length in these two prompts is the mean length of the real training sequences.

The prompts are for the default setting, with 50 sequences per class (100 in total). To generate a different number of sequences, change only the numbers in the last requirement.

The text is the same as in Supplementary Note 1 of the paper, including the Markdown headings and the bold sequence length.

When processing the answers for `human_nontata_promoters.txt`, pass the class names to `generation/process.py`, because the positive class name starts with "Non-":

```bash
--positive_name "Non-TATA promoter-like" --negative_name "Non-promoter-like"
```
