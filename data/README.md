# Benchmark data

This folder holds unchanged copies of the two public benchmarks used in the paper, exactly as downloaded from their official releases. Nothing here was generated or processed by us.

## NT: Nucleotide Transformer downstream tasks (revised)

- Source: Hugging Face dataset [InstaDeepAI/nucleotide_transformer_downstream_tasks_revised](https://huggingface.co/datasets/InstaDeepAI/nucleotide_transformer_downstream_tasks_revised), revision `851f9946252e90c665cdb3cc3eedb78f1f26197c`.
- Content: 18 tasks, one folder per task, each with `train.parquet`, `test.parquet` and the same sequences in FASTA format (`train.fna`, `test.fna`). `NT/README.md` is the original dataset card (task list, sequence lengths and data sources).
- Every file was checked against the SHA-256 checksum published by Hugging Face.
- Reference: Dalla-Torre, H. et al. Nucleotide Transformer: building and evaluating robust foundation models for human genomics. *Nature Methods* 22, 287–297 (2025).

## GB: Genomic Benchmarks

- Source: Zenodo record [10.5281/zenodo.16605299](https://doi.org/10.5281/zenodo.16605299) (Genomic Benchmarks, dataset version 0), code at [ML-Bioinfo-CEITEC/genomic_benchmarks](https://github.com/ML-Bioinfo-CEITEC/genomic_benchmarks).
- License: CC BY 4.0.
- Content: the 9 official archives `<task>_v0.zip`. Each archive unpacks to `<task>/<train|test>/<class>/<id>.txt`, one sequence per file.
- GitHub does not accept files larger than 100 MB, so `human_ensembl_regulatory_v0.zip` is stored in two parts. Join them and check all archives against the MD5 checksums published by Zenodo:

```bash
cd data/GB
cat human_ensembl_regulatory_v0.zip.part* > human_ensembl_regulatory_v0.zip
md5sum -c MD5SUMS
unzip -q human_enhancers_cohn_v0.zip   # unpack the tasks you need
```

- Reference: Grešová, K., Martinek, V., Čechák, D., Šimeček, P. & Alexiou, P. Genomic benchmarks: a collection of datasets for genomic sequence classification. *BMC Genomic Data* 24, 25 (2023).

If you use these data, please cite the original papers above.
