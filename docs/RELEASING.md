# Releasing Minus

Releases are cut by hand; there is no CI pipeline. A release is a `vMAJOR.MINOR.PATCH`
git tag on `main` plus a GitHub release. Boxes installed from a release see new ones
in **Settings → Minus Updates** and update with one button.

## Cut a release

```bash
git checkout main && git pull
tools/release.sh v0.2.0 --dry-run    # check what will happen
tools/release.sh v0.2.0
```

`tools/release.sh` refuses unless:

- the version looks like `vMAJOR.MINOR.PATCH` and is higher than every existing `v*` tag;
- you're on `main` with no local changes, exactly at `origin/main` (pull/push first);
- every Python file in the repo compiles.

It then creates an annotated tag, pushes it, and publishes a GitHub release marked
**Latest**. The notes are GitHub's generated notes since the previous release
(merged PRs + contributors), with a line naming the d1 model from
[`models/d1_model.json`](../models/d1_model.json) and how to update a box.
It needs the GitHub CLI (`gh`) logged in with push access.

## Shipping a new d1 model

1. Upload the three RKNN graphs (`vision_fp16.rknn`, `decide_ad_fp16.rknn`,
   `decide_screen_fp16.rknn`) to Hugging Face, in a subfolder such as `rknn/`.
2. Point [`models/d1_model.json`](../models/d1_model.json) at it: `name`,
   `hf_repo`, `subfolder`, `input_size`, a new `local_dir` (so the old model stays
   on disk until the new one is verified), and the files' `size` / `sha256`:
   ```json
   {"name": "minus-v0.3", "hf_repo": "TheGarageDev/Minus-v0.3", "subfolder": "rknn",
    "revision": "main", "local_dir": "/home/radxa/d1_models/minus-v0.3", "input_size": 320,
    "files": {"vision_fp16.rknn": {"size": 196169210, "sha256": "…"}, …}}
   ```
   (That is the current manifest: Minus v0.3. The next model is `Minus-v0.4` with
   `local_dir` `/home/radxa/d1_models/minus-v0.4`. A manifest with `"hf_repo": null`
   never downloads; boxes only verify a copied-in model.)
   Plus whatever code changes the new model needs (input size, question order).
3. Merge to `main` and cut a release.

On each box, "Update now" pulls the code first, then runs the rest of the update
with the **new** code, which sees the new model isn't installed, downloads it
(checksums verified), and restarts on it. If Minus doesn't come back up and stay up with the model loaded, the code
and model roll back. Boxes running from source get it the same way from `main`.

## What boxes do with releases

- **On a release tag:** offered the latest GitHub release only if it is *newer* (it
  contains what's installed). A release marked "Latest" that is older is ignored: a
  newer commit always beats an older release.
- **Running from source** (a branch tracking `origin/main` or another branch):
  compared with that branch, never with a release, so they're never moved back to an
  older release.
- **A branch with local commits or no upstream:** shown, never updated automatically.

## Tested (2026-10-17)

The whole process was run on a throwaway public copy of this repo: dry run, release
v0.1.0, a box on `v0.1.0` reading it through the GitHub API, release v0.2.0 and the box
upgrading to it, v0.1.0 forced back to "Latest" with the box staying on v0.2.0, and
the script refusing a lower version, an existing tag, a bad version string, local
changes, an unpushed commit and the wrong branch. One thing to expect: GitHub's
unauthenticated API can return the previous "latest" for about a minute after
publishing, so a box that checks right away sees the new release on its next check.
