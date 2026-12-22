Real-Time Facial Expression Recognition for Human-Robot Interaction

A small, real-time facial expression recognition model for robots. Besides reporting accuracy on clean photos, it is tested for robustness under realistic robot camera conditions: dim and bright lighting, sensor noise, motion blur and partial occlusion.

Scope

My first plan was a demographic fairness audit, to check whether the model works equally well across race, gender and age groups. A proper audit needs a dataset with consented demographic labels, such as FairFace or UTKFace. I did not want to guess demographic labels from names or appearance, because that would be unreliable and ethically questionable. So for this version I focused on a robustness audit instead: does the model still work under the lighting, blur and noise a real robot camera sees? It is a different question, but it matters for the same reason, which is whether the model is safe to deploy.

A fairness audit on FairFace or UTKFace is planned as future work.

Dataset

A subset of muxspace/facial_expressions: 900 real face images, 6 emotion classes (anger, disgust, happiness, neutral, sadness, surprise), 150 images per class, resized to 96x96 grayscale to keep the repo small (3.6 MB).

Methods
Model (src/model.py): a small CNN with about 24K parameters. It is kept small on purpose, because real-time interaction needs fast inference more than the highest possible accuracy.
Latency benchmark: measures single-frame inference time, because a robot processes a live camera feed one frame at a time, not in batches.
Robustness audit (src/robustness.py): measures accuracy under 5 simulated conditions: dim lighting, bright lighting, sensor noise, motion blur and partial occlusion. Each one is a real image transform that can be checked.
Setup
bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
Usage
bash
python -m src.train --epochs 25
python -m src.cli
Results

Classification: 25 epochs, 720 training and 180 validation images, 6 classes (chance is 16.7%).

Epoch	Val accuracy
1	16.7%
10	35.6%
19	42.2% (best)
25	38.3%

This is a modest result for a hard 6-class problem with a very small model and only 720 training images. More data and a larger model would improve it. The main goal of this repo is the testing method below, not the highest score.

Real-time latency:

3.37ms/frame (296.4 FPS) -> suitable for real-time HRI (15+ FPS threshold)

Robustness audit: accuracy under each condition, from the trained checkpoint in this repo.

Condition	Accuracy	Drop from clean
Clean (baseline)	42.2%	
Bright lighting	33.9%	8.3 pts
Dim lighting	28.9%	13.3 pts
Motion blur	21.7%	20.6 pts
Sensor noise	16.7%	25.6 pts (largest)
Partial occlusion	38.3%	3.9 pts

Main finding: the model is much more sensitive to sensor noise and motion blur than to partial occlusion. This is useful for deployment. For example, a better camera with lower noise would help more than worrying about a hand partly covering the face. A single accuracy number would not show this.

Testing
bash
python -m pytest tests/test_pipeline.py -v

8 tests, all passing. They check the model output shape and size, check that inference is actually fast, and check that each image transform does what it should: blur reduces local variance, occlusion sets a region to zero, and noise adds variance.

Future work
A demographic fairness audit using FairFace or UTKFace.
Adversarial robustness tests (FGSM and PGD) next to the natural condition tests.
Training on the full 13,690-image dataset with a larger model for a stronger baseline.
License

MIT for this code, see LICENSE. The dataset comes from muxspace/facial_expressions, which has its own license terms.
