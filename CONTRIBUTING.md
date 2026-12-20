# Contributing to UmeFrame

Thanks for helping. UmeFrame's goal is hand tracking on the Steam Frame that **just works**: good defaults, low power
use and as few settings as possible. Please read this before opening a pull request.

## Start from a real problem

Every PR has to say what problem it solves, before anything else.

- Describe what goes wrong today, who runs into it, and how to see it: steps to reproduce, a log line, a video, or a
  report from someone using UmeFrame.
- "Smoother", "more responsive" or "cleaner" isn't a problem on its own. Much of UmeFrame already works well, and a
  change to something that works needs to show what was actually wrong with it.
- Show that your change fixes it: before and after, on a Steam Frame, with the logs or numbers you looked at and what
  you noticed in use. Better on paper isn't enough.
- Rewrites of parts that already work (motion, timing, filters, gestures) are a hard sell. The current behavior was
  tuned by a lot of testing on the headset, so a replacement has to beat it there.
- AI tools are fine to use, but you're responsible for every line: understand it, test it yourself, and only send what
  you can explain. PRs that are a list of "possible improvements" nobody asked for or tested will be closed.

## One idea per pull request

- Each PR does **one main thing**, such as "improve hand recovery" or "fade the hand model in and out". Changes that
  only exist to support that thing belong in the same PR; anything else gets its own PR.
- No huge PRs that mix fixes, features and rewrites. They can't be tested one piece at a time, and we'll ask for them
  to be split.
- Keep commits readable: several focused commits are better than one giant commit.
- Fill in the description as below. The pull request template has the headings.

## What goes in the description

A PR without this will be sent back. "Fixes things" or "improves tracking" isn't a description.

- **The problem:** what goes wrong today and how to see it (see "Start from a real problem").
- **Each change and what it's for:** one line per change, saying which problem it fixes or what it improves. If a
  change exists only to support another one, say so. If you can't say what a change is for, leave it out.
- **Human test cases:** what you actually did on a Steam Frame to check it, and what you saw before and after. For
  example: "Waved my right hand fast across the view 20 times. Before: it vanished for about half a second most
  times. After: it stayed visible, and pinch-dragging a window didn't drop." Include the general cases from
  "Testing" below.
- **Measurements:** the log lines or numbers you compared (CPU, battery, losses), before and after.
- **What it could break:** anything you're unsure about or didn't test.
- **Code from elsewhere:** if any of it came from another project, say which, and its license (see "Code from other
  projects").

## Keeping your PR up to date

- Start from the current `main`, and keep the PR mergeable. When `main` moves on, **rebase** onto it rather than
  merging `main` into your branch, and fix the conflicts yourself: you know your change best.
- Force-pushing your PR branch is fine, but leave a short comment saying what changed, so testers know to rebuild.
- Leave "Allow edits by maintainers" on. We sometimes push a small fix or a test to your branch before merging, and
  we'll say so in the PR.

## Settings: as few as possible

The settings pages should stay small and clear. Too many options make the app feel cluttered and confusing.

- **New features are on by default**, with their tuning chosen by you. Don't add an on/off switch "just in case".
- **Tuning values (timings, thresholds, rates) go in the config files only**: `handtracking.conf` for the tracker,
  `driver.txt` for the SteamVR driver, each with a comment saying what it does and what 0 or off means. Don't add
  them to a settings page. People who want to tune can be pointed to the config.
- **Only add a setting to a settings page when it's genuinely a matter of preference** (something different people
  will reasonably want differently), not to expose internals. If you think a new setting belongs on a page, explain
  why in the PR.
- **Removing a feature removes all of it:** its code, its config entries and comments, its settings page rows and its
  docs. Old configs that still name it must keep working (ignored, or treated as the nearest current option).
- **Changing a default reaches only new installs.** The installer keeps values people already have, so a default you
  change won't reach anyone who has the old value written in their config. Say in the PR if existing users need to do
  anything.

## Battery and performance come first

While tracking still runs on the Frame's CPU, power use is a top priority.

- A change shouldn't noticeably raise power use; keeping it where it is is the baseline, and lowering it is a bonus.
- Include the tracker's CPU numbers before and after (from `journalctl --user -u fht-trackerd`; it logs tracker CPU,
  backend time and battery every 10 s). Measure on battery, not on the cable, so the battery reading is the real draw.

## Frame and PC versions

The tracker on the Frame and the driver on the PC talk to each other over Steam Link, and people don't always update
both.

- If you change what goes between them (the hand packets or the hello), bump the version in `include/fht/protocol.h`.
  Mismatched versions must show the "update UmeFrame on the PC / this Frame" note, never fail silently.
- Test over Steam Link as well as on the Frame whenever your change touches the driver or the packets.

## Defaults and logs

- Keep the existing tuned defaults unless you have measurements. A PR that changes a default should say what was
  measured.
- Keep the existing log lines (camera brightness and timestamps, clock sync, the PC version check and the like):
  they're used for user support. New log lines are welcome.

## Testing

- Always run through the general cases, whatever your change is about:
  - navigating the SteamVR dashboard with your hands;
  - OpenXR games, including pinch as the trigger and one app that uses the passthrough cameras (Cubism or
    Arcturus Vision Camera);
  - games that use SteamVR's hand tracking data, such as The Lab, Half-Life: Alyx or Aperture Hand Lab;
  - games that use the Frame controller to its fullest, such as VR mods like Cyberpunk 2077 VR or Titanfall 2 VR;
  - PC VR (streaming from a PC with Steam Link);
  - swapping between controllers and hands, both ways;
  - updating over the previous release, with its config files still in place.
- Test at every **Tracking frequency** (Default, Auto 60 Hz, 60 Hz and 90 Hz), not just one. Values that depend on
  the rate should scale with it or be set per rate.
- For motion or driver timing changes, also check a couple of display refresh rates (e.g. 90 and 120 Hz).
- Add tests to `tests/` for anything that can be tested off the headset, especially new core logic (filters,
  prediction, gestures, parsing). Test what the code promises, not just today's numbers.
- Build with `release\build_local.ps1` and say in the PR that it finished. It runs the tests, and a failing test stops
  the build. We build locally, not with GitHub Actions, so don't rely on CI.

## Never in a pull request

- **Meta's files:** models, weights, firmware, or anything extracted or converted from them. The installer builds
  these on each person's own machine from their own download, and they can't be in the repo.
- **Your headset's data:** calibration files, camera images or recordings of your room, logs with your network
  addresses. Describe or crop what matters instead.
- **Secrets:** tokens, keys, passwords.

## Code from other projects

- Say where it came from and under what license, in the PR description and in a comment at the top of the copied
  files. Keep its copyright and license notice.
- Its license has to allow it to be part of UmeFrame. If you're unsure, ask in the PR before doing the work.
- What you contribute yourself is under UmeFrame's license (see `LICENSE`).

## Other notes

- Prefer native over custom where it's reasonable, e.g. SteamVR's own settings page over a separate app.
- Don't edit the top-level `README.md` directly: it's generated, so changes there get overwritten. Suggest README
  changes in your PR description instead.
- PRs are sometimes brought in by hand, so your commits may be applied with small changes; you'll be credited as the
  author.
