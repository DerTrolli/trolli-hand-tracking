## Problem

<!-- What goes wrong today, who runs into it, and how to see it. "Improves X" isn't a problem. -->

## Changes

<!-- One line per change and what it fixes or improves. Say if a change only supports another one. -->

-

## How I tested it on a Steam Frame

<!-- What you did and what you saw, before and after. Example: "Waved my right hand fast across the view 20 times.
Before: it vanished for about half a second most times. After: it stayed visible." -->

-

General cases (see CONTRIBUTING.md):

- [ ] SteamVR dashboard with hands
- [ ] OpenXR games, pinch as the trigger, and an app that uses the passthrough cameras
- [ ] SteamVR hand tracking games, e.g. The Lab, Half-Life: Alyx
- [ ] VR mods that use the Frame controllers fully, e.g. Cyberpunk 2077 VR, Titanfall 2 VR
- [ ] PC VR over Steam Link
- [ ] Swapping between controllers and hands, both ways
- [ ] Updating over the previous release with its config still in place
- [ ] Every Tracking frequency: Default, Auto 60 Hz, 60 Hz and 90 Hz
- [ ] `release\build_local.ps1` finishes (it runs the tests)

## Measurements

<!-- Tracker CPU, battery (on battery, not the cable), losses or other log lines, before and after, on the same headset. -->

## What it could break

<!-- Anything you're unsure about or didn't test. Anything existing users have to change by hand. -->

## Code from elsewhere

<!-- Delete this section if everything is your own. Otherwise: which project, its license, and which files. -->

- [ ] No Meta files, headset calibration, camera images or secrets in this PR
