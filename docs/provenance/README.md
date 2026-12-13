# Source provenance

`source_manifest.json` maps released files to the original development files
and records hashes from the initial release cleanup. Original source paths
are retained as provenance, including historical package names.

`checks.json` records local verification and its limitations. The repository
has no GitHub Actions workflow; checks can be run locally with:

```bash
python -m unittest discover -s tests -v
```

After preparing data, run `python -m preprocessing.materialize --verify-only`
to verify the local files against the paper-data manifest.

`legacy/` retains historical data construction and evaluation scripts as
reference material. Use the maintained commands in `preprocessing/`,
`evaluation/`, `training/` and `scripts/` for normal operation.
