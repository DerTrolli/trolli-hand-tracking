# Promotion rules: test repo, fork branch, fork main

How hand-tracking work moves between the two repositories. The same document lives in both:

- **Test repo** = [DerTrolli/frame-hand-tests](https://github.com/DerTrolli/frame-hand-tests) (tools, recorder, training, installer, docs).
- **Fork** = [DerTrolli/trolli-hand-tracking](https://github.com/DerTrolli/trolli-hand-tracking) (fork of Minty245/UmeFrame, the tracker and driver code).

Current layout (agreed Dec 19, unchanged): fork `main` equals upstream; every feature is a branch with a draft PR
against `main`; `trolli/integrated` is the combined test build (upstream plus all feature branches listed in
`tools/sync/features.txt`, rebuilt by the sync workflow). Never commit directly on `trolli/integrated` or on fork `main`.

## The four stages

| Stage | Where | Entry condition |
|---|---|---|
| 0. Idea / experiment | Test repo branch | None. Notes and offline scripts are fine. |
| 1. Candidate | Fork: feature branch + **draft PR** to `main` | Touches UmeFrame code (tracker, driver, viewer); builds; offline tests pass; default is **off** for functional features (rule 2 below). |
| 2. Integrated | Fork: branch added to `features.txt`, so it is in `trolli/integrated` | Stage 1 plus: merges cleanly with the other features, CI green on `trolli/integrated`. |
| 3. Fork main | Fork: PR marked ready, merged | Stage 2 plus a passed headset test (below) and Trolli's go. |

## What stays in the test repo

Anything that is not UmeFrame source code: recorder and recording app, labelling and training, benchmark and scoring
tools, installer and menu, style sheet, research notes, models and their metrics (models are never committed to the
fork; UmeFrame's models are CC BY-NC and are never redistributed). A tool never moves to the fork just because it is
useful; it moves only if the tracker itself must change. The test repo documents each fork feature (status, headset
plan) and links to the fork PR; the fork holds only the code and a short README note.

## When it becomes a draft PR in the fork

Only when the change edits fork code: a patch to the tracker, driver or hand viewer, or a hook the tracker needs. Rules:

1. One feature per branch, named `claude/<topic>`, based on current fork `main`. Keep each PR small enough to review
   and to drop alone.
2. Default behaviour is unchanged for **functional** features: anything that changes what the tracker does or how
   you use it ships off, or with a setting that defaults to upstream's behaviour. Examples: the hand finder instead
   of MediaPipe, the menu gesture (how you hold your hand to open it), gaze select, touch, the NPU backbone, and
   anything that records data. **Visual-only** changes that leave tracking, gestures and input exactly as upstream
   has them may default on, for example the 3D hands fix (it changes how the hands are drawn, not how they behave).
   Such a PR says "visual only, on by default" and how to switch it off (Trolli, Dec 19).
3. The PR body says: what it does, how to switch it off, what upstream already has (check upstream main and its open
   PRs first), and which test-repo doc holds the status.
4. Port patches onto the **new** upstream; do not carry stale ones. A conflict with upstream is solved in the branch.

## When it merges to fork `main`

All of these, in order:

1. Build and automated tests pass in CI (`fht_tests`, hand-view tests, finder tests where they apply).
2. Smoke checks pass offline (installer self-test, replay or bench run on recorded data, no regressions in the
   benchmark numbers).
3. It has run on the headset as part of `trolli/integrated` in an announced, time-boxed test and the result is
   written down (test repo `docs/STATUS.md` or the feature's doc).
4. No open bug in it that affects pinch, menu or tracking stability.
5. **Trolli says go.** Merging to fork `main` moves the fork away from upstream, so it is never automatic.
6. Preferably offer it upstream first (Minty245/UmeFrame PR). If upstream merges it, the fork branch is dropped and
   the sync brings it back as upstream code.

## Device-test rules (apply to every stage)

- **No on-device test until builds, automated tests and smoke checks have passed.** No exceptions for "small" patches.
- Never push and activate live. Installs never switch a functional feature on; the test switches it on.
- Announce each test first (what, how long, what to watch), time-box it (about 30 s for risky features) and let it
  switch itself off afterwards.
- No heavy jobs on the Frame while it is worn; no installs while a game is running; hold Frame standby until an
  install is done.
- Back up the replaced files on the Frame before an install; keep the way back documented.
- One combined update and one SteamVR restart per round, not piecemeal installs.
- Result of every device test is written down, including failures.

## How a failed or unwanted feature is removed

1. **Switch off first.** Set the feature's default off (or remove it from `features.txt`) so `trolli/integrated` no
   longer contains it. This is reversible and needs no history change.
2. Rebuild `trolli/integrated` (sync workflow) and check it passes the tests without the feature.
3. Record why in `docs/DECISIONS.md` of the test repo (date, what failed, evidence). Keep the research.
4. **Close the draft PR** with a one-line reason linking that entry. Keep the branch for 30 days, then delete it
   (deleting branches needs Trolli's go).
5. If the feature was already merged to fork `main`: revert it with a normal revert PR (never rewrite history) and
   follow steps 2 to 4.
6. On the headset: restore from the backup of the previous build; confirm tracking and passthrough are healthy
   before anything else.

## Housekeeping

- Fork `main` stays fast-forwardable to upstream as long as no feature is merged; if one is, say so in the fork README.
- Each fork PR and the test repo `docs/STATUS.md` list the same state; update both when a stage changes.
- Privacy: no recordings, serials, guest names or personal data in either public repository.
