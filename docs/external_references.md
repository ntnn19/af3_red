# External-reference repulsion

This guide describes the default `--repulsion_metric=ca_rmsd` behavior.
For ligand metrics, whole holo structures, the optional `referenceLigandChain`
field and per-reference skipping, see [the v3 metric guide](ligand_metrics.md).

For a single-input workflow that reuses ordinary template coordinates and
mappings, see [template-derived repulsion](template_repulsion.md). It retains
template conditioning and needs no separate manifest.

## What this extension does

Load a fixed set of explicitly mapped protein structures as repulsion references
before the first diffusion sample. The structures do **not** become ordinary
AF3 templates. Template conditioning remains controlled by each protein's
`templates` input field, independently of this feature.

New flags:

| Flag | Default | Meaning |
|---|---|---|
| `--repulsion_references` | unset | Path to the manifest described below |
| `--repulsion_from_templates` | `false` | Also reuse raw protein templates while preserving conditioning |
| `--bias_history` | `true` | Also repel from eligible predictions of earlier seeds |

The existing `--bias_weight`, `--bias_sigma`, `--bias_tmin`, and `--n_smooth`
control both external and history reference contributions. All active
contributions are **summed**, not averaged. Adding duplicate or many similar
references strengthens their effective influence; deduplicate the bank and
reassess the bias weight when changing its size.

With no new options, the original history-only path is retained. Setting
`--bias_history=false` without a manifest or template-derived references
disables reference repulsion, which is useful as a control. No network layers
or learned parameter shapes change.

## Quick start

Run from the repository root in your normally installed AF3-ReD environment.
You still need legitimately obtained AF3 parameters and a compatible GPU.

```bash
python run_alphafold.py \
  --json_path=your_input.json \
  --repulsion_references=your_references.json \
  --bias_history=false \
  --run_data_pipeline=false \
  --model_dir="$MODEL_DIR" \
  --output_dir="$OUTPUT_DIR"
```

All chains must have their required pipeline inputs populated when
`--run_data_pipeline=false`. For MSA-free protein chains, explicitly set
`"unpairedMsa": ""` and `"pairedMsa": ""`. Set `"templates": []` for
template-free prediction, or supply ordinary templates to retain conditioning.
Omitting fields or setting them to `null` is not equivalent to disabling
searches.

Omit `--bias_history=false` to combine fixed external references with generated
history. External references remain active across all seeds; history references
never overwrite them.

## Manifest version 1

```json
{
  "version": 1,
  "references": [
    {
      "name": "known-state",
      "mmcifPath": "structures/known_state.cif",
      "chains": [
        {
          "queryChain": "A",
          "referenceChain": "J",
          "queryIndices": [0, 1, 2, 3, 4, 5],
          "referenceIndices": [0, 1, 2, 3, 4, 5]
        }
      ]
    }
  ]
}
```

- `mmcifPath` is an absolute path or a path relative to **the manifest's
  directory**, not the current working directory. Files must be plain-text
  mmCIF; PDB and compressed input files are not supported by this loader.
- `name` must be unique within the manifest.
- `queryChain` identifies a protein chain in the AF3 input.
- `referenceChain` is the reference's native AF3/internal chain ID
  (`label_asym_id`), not an author chain label. The existing parser's internal
  chain IDs are authoritative.
- `queryIndices` are zero-based positions in the **full query sequence**.
- `referenceIndices` are zero-based positions in the reference chain's
  **full polymer sequence, including unresolved residues**, as enumerated by
  AF3's `iter_residues(include_unresolved=True)`. They are not author residue
  numbers, resolved-atom ordinals, or necessarily `label_seq_id - 1`.
- Mapping lengths must match. All mappings are explicit and one-to-one within
  each reference. No homolog alignments, missing-residue shifts, or symmetric
  chain permutations are guessed.
- Mapped amino acids must match by default. For an intentional substitution or
  nonstandard residue, add `"allowSequenceMismatch": true` to that chain mapping.
  This permits mismatches; it does not compute an alignment.
- Include multiple chain entries in one reference to retain their joint
  complex geometry, and multiple reference entries to avoid multiple structures.
- The first mmCIF model is used. Split an NMR ensemble into separate files if
  more than one model should act as a reference.

Unknown fields, duplicate JSON keys, duplicate assignments, out-of-range
indices, nonfinite observed coordinates, and insufficient geometry fail with
an error rather than silently changing the correspondence.

## Coverage, fitting, and history

Only resolved mapped **protein Cα** coordinates participate in the external
distance calculation. Missing Cα atoms remain masked out and are never treated
as valid coordinates at the origin. Every external reference must retain at
least three non-collinear Cα positions, both before and after chain selection.
This is a geometric minimum, not a recommendation that three residues
adequately characterize a conformational state.

The existing `--fit_all` / `--fit_chain` flags select chains for fitting,
comparison, and repulsion. Every reference has its own overlap, centroid,
proper-rotation fit, and residue-count normalization. Smoothed forces do not
cross chains or missing-coverage gaps; excluded residues do not receive them.
The Cα displacement is applied to valid predicted atoms of each covered residue,
as in AF3-ReD. No direct ligand or nucleic-acid repulsion is added.

External reference coverage does not use B-factors or predicted confidence.
Generated history retains the first generated seed's mean Cα pLDDT selection
(`--plddt_min`), additionally restricted to active protein fitting residues.
That confidence mask is initialized independently of the external bank.

In the new path, the first generated seed supplies history anchors, and
`--bias_restrict` / `--cut_rmsd` control which *later generated predictions*
are admitted to history relative to those anchors. They do **not** deactivate
external references and do not redefine the anchors as the first manifest
entries. With fewer than three confident fitting residues, generated history
is inactive; valid external references still operate.

## Included MSA-free examples

The example inputs use the real 80-residue PrgI sequence from the already
bundled `7rye.cif`, mapping query chain A to reference chain J. The first two
reference residues are unresolved. These are software-usage examples, **not**
a benchmark or a claim that this target has an alternative state to discover.

```bash
# MSA-free and template-free; fixed external repulsion only.
python run_alphafold.py \
  --json_path=examples/external_references/msa_free.json \
  --repulsion_references=examples/external_references/references.json \
  --bias_history=false --run_data_pipeline=false \
  --model_dir="$MODEL_DIR" --output_dir="$OUTPUT_DIR/template_free"

# Same negative reference, with independent ordinary template conditioning.
python run_alphafold.py \
  --json_path=examples/external_references/msa_free_with_template.json \
  --repulsion_references=examples/external_references/references.json \
  --bias_history=false --run_data_pipeline=false \
  --model_dir="$MODEL_DIR" --output_dir="$OUTPUT_DIR/with_template"
```

These commands were not executed as GPU predictions. The input JSON,
native-parser mappings, reference coverage, driver flags, and small CPU sampler
were checked separately; see `VALIDATION.md`.

## Testing and interpretation

```bash
PYTHONPATH=src python -m pytest tests -q -ra
```

The math, bookkeeping, and injected-driver tests require no model weights.
The real-parser test additionally needs a built AF3 native extension and its
normal resource prerequisites. The small actual-sampler test needs Haiku.
Optional dependency-based skips are reported explicitly by pytest.

For an evaluation, compare template conditioning on/off and external repulsion
on/off with matched seeds and prediction budgets, keeping history settings
fixed. A larger reference RMSD is not evidence of a valid alternative state.
Check structural geometry, relevant motions/contacts, confidence, and available
experimental constraints. Full-length template conditioning can oppose the
requested movement; keeping it separate allows that effect to be tested.

Limitations: GPU/weight-backed inference and biological benefit have not been
validated for this extension. There is no automatic homomer permutation
handling, no reference weighting/normalization, no physical free-energy
interpretation, and no new residue-range selection flag. For complexes,
selecting and fitting only one moving chain removes its rigid-body motion;
include the relevant partner chains when their relative placement matters.

## Compatibility note

The uploaded driver imported `alphafold3.common.gpu_compatibility`, but that
module was absent from the supplied archive. This package restores the small
device-selection and capability-normalization helper so that import succeeds.
It does not establish Blackwell or other GPU compatibility. The uploaded README
also refers to a Blackwell guide/smoke script that was not present; those
unrelated artifacts are not recreated by this feature.
