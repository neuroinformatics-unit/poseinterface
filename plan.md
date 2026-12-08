# Plan: PoseMark clip predictions format

Tracking issue: #93. This PR (#98) builds on #91, which is merged as is.

## Decisions

### Overall approach

- Predictions use the **same format as labels** (`images`, `categories`, `annotations`), plus a few added fields.
- For now we only define **clip predictions** (`clippredictions.json`, the counterpart of `cliplabels.json`). Frame-level predictions (`framepredictions.json`) can be added later in the same way, e.g. for pose estimators evaluated on `Test` frames.
- Benefits: one reader handles both, predictions can be matched to ground truth on `(image_id, track_id)`, and predictions turn into labels by dropping the score fields (useful for proofreading).

### Identity (labels and predictions)

- Optional top-level `tracks` array: `[{"id": 1, "name": "mouse0", "category_id": 1}]`.
- Optional `track_id` on each annotation, pointing to an entry in `tracks`.
- Rule: `track_id` is optional as long as every image has at most one annotation, and required once any image has more than one. Existing label files stay valid.
- Not needed for single-animal data; keeps the door open for multi-animal support.
- For point trackers, the `track_id` in the start labels gives each tracked instance its identity in the predictions.
- Also the way to fix #97 (individuals currently written as categories go into `tracks`). That fix is a separate PR.

### What predictions add

- **`keypoints`** stays `[x, y, v, ...]`. `v` is the tool's own visibility decision: `2` predicted visible, `1` predicted occluded, `0` no prediction. We don't apply thresholds ourselves.
- **`keypoint_scores`** (optional): one entry per keypoint, in the same order as `keypoints`. Each entry is a number or `null` (e.g. for keypoints with `v = 0`). Ideally the tool's raw score, not rescaled; the only promise is "higher means more confident".
- **`score`** (optional): instance score, only if the tool outputs one. Evaluation code can compute a fallback (e.g. the mean of `keypoint_scores`).
- **`info`** (required in predictions, unconstrained in labels):
  - required: `run_id`, `tool`, `poseinterface_version`, `date_created` (ISO 8601)
  - optional: `tool_version`, `model`, `device`, `parameters` (object), `source_labels` (e.g. the `startlabels.json` used as queries)
  - The list can change as we go.

Example annotation:

```json
{"id": 1, "image_id": 0, "category_id": 1, "track_id": 1,
 "keypoints": [922.9, 537.1, 2, 901.1, 555.1, 1],
 "keypoint_scores": [0.97, 0.41]}
```

The standard COCO fields `bbox`, `area`, `iscrowd` and `num_keypoints` are allowed but not required, in both labels and predictions. Our writers keep writing them (derived from the keypoints) for compatibility with COCO tooling, e.g. pycocotools' OKS evaluation uses the ground truth's `area`.

### File naming and location

- A `Predictions` folder at the same level as `Train` and `Test`, with the usual structure below it:
  `Predictions/<ProjectName>/sub-<subjectID>_ses-<sessionID>/Clips/`.
  This relies on each session belonging to exactly one split, as the spec already requires.
- One file per clip per run:
  `sub-<subjectID>_ses-<sessionID>_cam-<camID>_start-<frameID>_dur-<nFrames>_run-<runID>_clippredictions.json`.
- `<runID>` is **required** and **alphanumeric**, like other values. It is supplied by the caller (e.g. a required `--run-id` CLI argument), so all clips from one run share it.
- `run-<runID>` in the filename must match `info.run_id`. All other run details live in `info`.
- To avoid typos in the long `clippredictions` suffix, code never spells it out: a single `CLIP_PREDICTIONS_SUFFIX` constant is used by the writer, the validator and anything that searches for these files, and the validator rejects any other suffix.

### Pixel coordinate convention

- (0, 0) is the **centre** of the top-left pixel. This applies to **all** PoseMark files, labels and predictions.
- If a tool uses another convention, poseinterface converts before writing. For point trackers this goes both ways: queries from the start labels are converted into the tool's convention, and outputs back into PoseMark's.
- For now we assume all supported tools (DLC, LP, SLEAP, CoTracker, TAPNext) already use pixel centres. To be confirmed later.

### Validators

- JSON Schema + `attrs` classes, following movement's file validator pattern (`_json_validator(schema, custom_checks, data_attr)`, schemas as Python dicts).
- Copy the small `_json_validator` pattern instead of importing movement's private helpers. Later, consider proposing that movement make them public.
- Declare `attrs` and `jsonschema` as direct dependencies (both already come in through movement). Bump to `movement>=0.18` only if we end up reusing something from it.
- **Labels validator** (`ValidClipLabels`): covers `cliplabels` and `startlabels`.
- **Predictions validator** (`ValidClipPredictions`): extends the labels one.
  - JSON Schema: `allOf: [labels schema, predictions additions]`. So the labels schema must not set `additionalProperties: false`.
  - Python checks: runs the labels checks, then its own.
- Python checks (beyond what JSON Schema can express):
  - Both: every `image_id` refers to an image; every `track_id` refers to an entry in `tracks`; `track_id` is present when any image has more than one annotation; image IDs are `0…n-1`; `file_name` frame numbers match `start` and `dur` from the filename.
  - Predictions only: `keypoint_scores` has one entry per keypoint; `run-<runID>` in the filename matches `info.run_id`.

## Work items for this PR

1. **Spec** (`docs/source/posemark.md`):
   - pixel coordinate convention (all files)
   - optional `tracks` / `track_id` in the label format
   - `Predictions` folder in the folder structure and the example
   - `run` key in the key table, `clippredictions` suffix
   - new section for clip predictions (`clippredictions.json`)
2. **Validators**: JSON schemas and `ValidClipLabels` / `ValidClipPredictions`, with tests.
3. **Writer** (`poseinterface/trackers.py`, from #91):
   - rename `write_cliplabels` to `write_clippredictions` and write only the new format (drop the COCO results-list option and the `_cliplabels` output)
   - required `run_id`; fill `info`. Trackers need a `name` (and ideally a version) attribute for this.
   - optional per-keypoint scores
   - `track()` contract: inputs and outputs use PoseMark's pixel convention
   - validate the output with `ValidClipPredictions`
   - add `--run-id` to the shared tracker CLI arguments

## Deferred

- `framepredictions.json` and a `framelabels` validator.
- How to treat an annotation whose keypoints all have `v = 0` (not seen in practice yet).
- Visibility probabilities (e.g. a `keypoint_visibility_scores` field).
- Raw scores from CoTracker3 (its `torch.hub` wrapper thresholds visibility at `> 0.9` and drops confidence) and TAPNext++ (returns booleans). Getting them means calling the underlying models directly.
- Checking each tool's pixel convention (DLC, LP, CoTracker, TAPNext).
- Fixing #97.
