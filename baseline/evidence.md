# What transfers between modalities?

Use the [current baseline](README.md) for spoken questions about moving
digits. Each row below compares models within one protocol. Percentages
are means over paired seeds 17, 29 and 41 on CPU with PyTorch 2.9.1.
The data are MNIST, FSDD and, for motion, synthetic English questions.
The six question voices were Daniel, Fred, Karen, Kathy, Moira and Samantha
at the five rates in the [data specification](../transfer/README.md#spoken-motion-questions).
Different recordings can change the scores.

**+** supported in the stated test · **−** degraded or failed · **±** mixed.
Image and sound scores use separate classifiers. A correct digit prediction
does not measure speech naturalness or drawing quality.

| Finding | Paired observation | Practical implication |
| --- | --- | --- |
| + [Contrastive alignment without words](../transfer/ablation.py) | On ordered frames, adding different-digit negatives raised the share of clips with both audio answers correct from 2.04% to 40.19%. Both images rose from 5.56% to 70.19%. | Keep distinct-digit negatives. Pair construction still requires digit labels. |
| ± [Symmetric vs word alignment](../transfer/README.md#alignment-voice-and-workspace-controls) | Audio pairs rose from 39.07% to 42.59%, but only one seed improved. Image pairs fell from 77.96% to 75.93%. | Symmetry alone is insufficient evidence for replacement. |
| + [Voice conditioning](../transfer/ablation.py) | Adding speaker scale and bias raised audio pairs from 42.59% to 49.86%. The right digit survived all four voices on 48.98% of questions. | Apply voice selection at the acoustic head. Check content across voices. |
| + [Workspace vs MLP](../transfer/ablation.py) | Audio pairs rose from 32.04% to 42.59% and image pairs from 64.44% to 75.93%. Parameter counts differ by four. | Keep the workspace for this task. Compute was unmatched and several mechanisms changed together. |
| + [Contrastive motion training](../transfer/motion.py) | On separate lanes, all three outputs were correct for a single question in 52.66% vs 6.09% with symmetric alignment alone. Both questions passed in 27.59% vs 0%, with gains on all three seeds. | Keep the contrastive objective. Only detached image states train the text readout. |
| − [Fixed lanes](../transfer/motion.py) | The centered crop failed on crossing and disappearing digits, with 0% on both-question joint accuracy. | A fixed crop cannot serve as a general tracking method. |
| + [Learned tracking](../transfer/tracking.py) | The tracker improved both crossing tests on all three seeds with the same frozen workspace and decoders. | Use predicted tracks and a temporal median for the supported clip layout. |
| − [Extra update](../transfer/tracking.py) | Across 4,320 text decisions the first read got 3,411 right and the second 3,407. The second corrected 41 and broke 45. | Measure corrections and regressions at each depth. Only the final readout was trained. |

## Tracker comparison

Both questions must have correct text, image and spoken digit for the same
output voice. Average over four voices, 180 clips per scene and seed.
The [previous reference](https://github.com/averagedigital/TESSERA/tree/572e39774045898743e0213853d73a726d05c02b/baseline)
uses fixed lanes. The [tracking protocol](../transfer/README.md#tracking-across-crossings)
trains a separate CNN with synthetic position targets and reads the whole clip.

| Scene | Fixed lanes | Learned tracks |
| --- | ---: | ---: |
| Original lanes | 27.59% | 27.73% |
| Crossing | 0% | 27.45% |
| Crossing with three frames hidden | 0% | 26.39% |
| Crossing one frame earlier or later | 0% | 20.69% |

On crossings the text score was 80.09%. Repeating the middle frame gave
31.94%, repeating one question gave 46.94%, and reversing the clip with
updated targets gave 81.76%. Both inputs matter in this controlled task.
The crossing pair score varied from 11.94% to 38.06% by seed. The scenes
reuse digit pairs, so the 4,320 decisions are correlated.

## Updating the reference

For this tracking comparison, require at least two percentage points of
mean improvement across crossings and disappearances, wins on at least
two of three seeds, and at most two points of mean regression on original
lane pair accuracy, text, image, audio and speaker identity. Keep shifted
crossings as a separate stress test. For a different task, specify the
primary metric and guards before fitting. Record the control, measured
effect, limitations and reproduction command alongside each new decision.
Keep checkpoints and per-example outputs local.
