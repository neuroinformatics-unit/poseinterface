Following up on the offline discussion, I've had a go at pinning down requirements for the PoseMark predictions format. Below is a concrete proposal. I'd love to hear your opinions, especially on the open questions at the end.

## Main idea

I suggest that **predictions use the same format as labels, with a few added fields**:

- **Labels** (`framelabels`, `cliplabels`, `startlabels`) stay as they are, plus **optional** identity fields (see item 1 below).
- **Predictions** have exactly the same structure (`images`, `categories`, `annotations`), plus per-keypoint scores, an optional instance score, and information about the inference run that produced them.

For now I'd only define **clip predictions** (`clippredictions.json`, the counterpart of `cliplabels.json`). If we need frame-level predictions later (e.g. for pose estimators evaluated on `Test` frames), the same scheme extends easily to a `framepredictions.json`.

Advantages of this approach:
- One reader could handle both.
- Will be easy to match predictions to ground truth labels during evaluation, since they share the same structure and IDs.
- Predictions can be turned into labels by dropping the score fields (useful during proofreading).

## 1. Identity in labels (optional)

The labels format currently has nowhere to store individual identity (plain COCO doesn't either). For single-animal data we don't need it, since there's at most one annotation per image. But I think we should define it now as an optional field, so the door stays open for multi-animal support later:

- a top-level `tracks` array: `[{"id": 1, "name": "mouse0", "category_id": 1}]`
- a `track_id` field on each annotation, pointing to an entry in `tracks`

Proposed rule: `track_id` is optional as long as every image has at most one annotation, and required once any image has more than one. Existing label files remain valid.

`track_id` is what PoseTrack uses in its ground truth, and also what MMPose and the tracker code in #91 already use. For point trackers, the `track_id` in the start labels is what gives each tracked instance its identity in the predictions.

This would also fix #97: the individuals that `predictions_to_posemark` currently (wrongly) writes as categories would go into `tracks` instead.

## 2. What predictions add

- **`keypoint_scores`**: a list with one score per keypoint, in the same order as `keypoints`. It ideally holds the tool's raw score (not rescaled) and the only promise is "higher means more confident". It's **optional**, because some tools only output yes/no visibility.
- **`keypoints` stays `[x, y, v, ...]`**, with `v` being the tool's own visibility decision: `2` predicted visible, `1` predicted occluded, `0` no prediction. We don't apply any threshold ourselves.
- **`score`** (instance score): **optional**, only filled if the tool outputs one. Evaluation code can compute a fallback, if needed (e.g. the mean of `keypoint_scores`).
- **`info`** (a standard optional COCO field): which tool and version, model/checkpoint, `poseinterface` version, creation date, and input files (e.g. the `startlabels.json` used as queries).


### Why not the COCO results format?

In the results format, the third value of each keypoint holds the confidence `c` instead of visibility `v`. We'd have to give up one of the two, and some tools output both. Putting four values per keypoint (`[x, y, v, c]`) would break all COCO readers. A separate `keypoint_scores` list keeps both pieces of info and breaks nothing.

To check what's out there, I looked at how MMPose stores predictions:

- **In memory**, it keeps visibility and confidence apart: `keypoints`, `keypoint_scores` and (from its visibility head) `keypoints_visible`.
- **Its COCO results dump** writes `[x, y, keypoint_score]` and drops visibility. Its instance `score` is computed by the evaluation code according to a config setting (bbox score, mean keypoint score, or a combination), not output by the model.
- **Its PoseTrack18 dump** writes a full `images` / `categories` / `annotations` dict, with `[x, y, score]` keypoints, a separate per-keypoint `scores` list, an instance `score`, and `track_id`. This is the closest precedent to what I'm proposing.

I'd pick `keypoint_scores` over PoseTrack's `scores`, because `scores` vs `score` is easy to mix up.

## 3. File naming

- Suffix: `_clippredictions.json`, mirroring `_cliplabels.json`.
- So that runs from different tools can sit side by side, I'd put predictions in a separate tree that copies the corpus layout (similar to BIDS derivatives): `Predictions/<runName>/Test/<Project>/sub-…_ses-…/Clips/…_clippredictions.json`. The alternative is a `tool-<name>` key in each filename.

## Implications for #91

- `write_cliplabels` would write only the format above, so I'd rename it to `write_clippredictions`. That means dropping the COCO results-list option and the default `"annotations"` output, which currently writes `_cliplabels` files that look exactly like ground truth. `load_cliplabels` can keep its name, since it would read both labels and predictions.
- At the moment neither tracker can fill `keypoint_scores`. CoTracker3's `torch.hub` wrapper thresholds visibility (`> 0.9`) and throws away the confidence, and TAPNext++ returns a boolean. Getting raw scores would mean calling the underlying model directly. Not needed for a first version, since the field is optional.

## Open questions

1. Is the overall approach (predictions = labels + extra fields, with optional identity in labels) OK with everyone?
2. Separate `Predictions/<run>/` tree, or a `tool-<name>` key in each filename?
3. Should a frame with no annotation for a track ("not detected") count as different from an annotation whose keypoints all have `v = 0`?
4. Some tools output both a visibility probability and a confidence (e.g. CoTracker). Is `v` plus `keypoint_scores` enough, or do we also want an optional `keypoint_visibility_scores`?
5. Pixel coordinate convention: is (0, 0) the centre or the corner of the top-left pixel? Tools may differ, and a half-pixel offset would skew comparisons between them.
