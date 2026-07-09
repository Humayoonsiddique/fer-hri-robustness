# Real-Time Facial Expression Recognition for Human-Robot Interaction

A lightweight, real-time facial expression recognition model built for
robot deployment, audited for **robustness under realistic robot-camera
conditions** — dim/bright lighting, sensor noise, motion blur, partial
occlusion — rather than only reporting accuracy on clean lab photos.
Aligned with Bologna's AI programme, which explicitly names robotics,
human-machine interaction, and ethical/social issues as core pillars.

## A note on scope (read this first)

The original plan for this project was a **demographic fairness audit**
(does the model perform equally well across race/gender/age groups) —
the natural pairing with Bologna's "ethical and social issues" focus.
I couldn't build that honestly: a real demographic audit needs a dataset
with ethically-collected, consented demographic labels (e.g. FairFace,
UTKFace), and those are distributed via Google Drive/Dropbox rather than
a source reachable from the sandbox this repo was built in. Rather than
fabricate demographic labels or infer them from names/appearance (which
would itself be an ethically dubious shortcut), I pivoted to a
**robustness audit**: does the model hold up under the lighting/blur/
noise conditions a robot's camera actually encounters? This is a
different question, but a real and important one for the same "is this
AI safe to deploy" concern — and I could build it honestly with data
actually available.

**If you want the demographic fairness version**: download FairFace or
UTKFace yourself (both are free, well-documented academic datasets) and
I can build that audit against it as a follow-up.

## Dataset

Real subset of [muxspace/facial_expressions](https://github.com/muxspace/facial_expressions) —
**900 real face images**, 6 emotion classes (anger, disgust, happiness,
neutral, sadness, surprise), 150 images/class, resized to 96x96 grayscale
to keep the repo small (3.6MB).

## Methods

- **Model** (`src/model.py`): a small CNN (~24K parameters) — deliberately
  tiny, since real-time HRI needs low-latency inference, not maximum
  accuracy at any cost.
- **Latency benchmark**: measures real single-frame inference time (not
  batch throughput, which doesn't reflect how a robot actually processes
  a live camera feed one frame at a time).
- **Robustness audit** (`src/robustness.py`): evaluates accuracy under 5
  simulated deployment conditions — dim lighting, bright lighting, sensor
  noise, motion blur, partial occlusion — each a real, checkable image
  transform, not a hypothetical claim.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

```bash
python -m src.train --epochs 25
python -m src.cli
```

### Real results (this repo, this run)

**Classification** — 25 epochs, real 720-image train / 180-image val
split, 6 classes (chance = 16.7%):

| Epoch | Val accuracy |
|---|---|
| 1 | 16.7% |
| 10 | 35.6% |
| 19 | **42.2%** (best) |
| 25 | 38.3% |

Modest but real signal on a genuinely hard 6-class problem with a tiny
24K-parameter model and only 720 training images — honestly reported, not
inflated. Scaling data/model size would improve this; the point of this
repo is the *methodology* below, not chasing a leaderboard number.

**Real-time latency**:
```
3.37ms/frame (296.4 FPS) -> suitable for real-time HRI (15+ FPS threshold)
```

**Robustness audit** — accuracy under each simulated condition, real
output from this repo's trained checkpoint:

| Condition | Accuracy | Drop from clean |
|---|---|---|
| Clean (baseline) | 42.2% | -- |
| Bright lighting | 33.9% | -8.3 pts |
| Dim lighting | 28.9% | -13.3 pts |
| Motion blur | 21.7% | -20.6 pts |
| Sensor noise | 16.7% | **-25.6 pts (largest)** |
| Partial occlusion | 38.3% | -3.9 pts |

**The finding that matters**: this model is far more fragile to sensor
noise and motion blur than to partial occlusion — useful, actionable
information for deployment (e.g., prioritize a better camera/lower ISO
over worrying about the person's hand partially covering their face).
A raw accuracy number alone would never have surfaced this.

## Testing

```bash
python -m pytest tests/test_pipeline.py -v
```

8 tests, all passing: verifies model output shape and size (small enough
for real-time use), verifies inference is actually fast (not just
architecturally small), and — importantly — verifies each perturbation
function does what it claims (blur actually reduces local variance,
occlusion actually zeros out a region, noise actually adds variance) via
checkable mathematical properties, not just "the function didn't crash."

## Extending

- Build the demographic fairness audit against FairFace/UTKFace (see
  scope note above) once you have local access to download them.
- Add adversarial robustness (FGSM/PGD perturbations) alongside the
  natural-condition robustness audit here, for a more complete safety
  picture.
- Scale to the full 13,690-image source dataset and a larger model for a
  stronger baseline accuracy to audit robustness against.

## License

MIT for this code — see `LICENSE`. Dataset from
[muxspace/facial_expressions](https://github.com/muxspace/facial_expressions),
which has its own license terms.
