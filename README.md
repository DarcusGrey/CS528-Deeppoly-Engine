# CS528 DeepPoly Engine

A Python implementation of **DeepPoly**, the abstract domain for certifying neural network robustness from
[Singh et al., *An Abstract Domain for Certifying Neural Networks*, POPL 2019](https://doi.org/10.1145/3290354),
with an interactive Streamlit demo and a command-line verifier.

## Read

- [Presentation slides](DeepPoly_Presentation_v2.pptx)
- [The DeepPoly paper](DeepPoly.pdf) and our [technical reference notes](DEEPPOLY_PAPER_REFERENCE.md)
- [Web app guide](WEBAPP_USER_GUIDE.md)

## Run

The trained network and 100 MNIST test images are included, so nothing else needs downloading.

```bash
git clone https://github.com/DarcusGrey/CS528-Deeppoly-Engine.git
cd CS528-Deeppoly-Engine
pip install -r requirements.txt
```

Web app (opens at http://localhost:8501):

```bash
streamlit run app.py
```

Command line:

```bash
python verify.py --model paper                                  # worked example from the paper
python verify.py --model mnist --sample 0 --epsilon 0.02        # L-infinity robustness on MNIST
python verify.py --model rotate --sample 0 --angle 5 --batches 4  # rotation robustness
```

Tests:

```bash
pytest
```

## Models

| Model | File | Description |
|---|---|---|
| MNIST 3x50 | `models/mnist_relu_3_50.onnx` | Fully connected ReLU network (784-50-50-10) from the ERAN benchmark set |
| Paper example | `models/paper_example.py` | Small network from Figures 2 and 3 of the paper, weights defined in code |

## Layout

| Path | Contents |
|---|---|
| `deeppoly_engine/` | Abstract domain, transformers, back-substitution, rotation and interval baseline |
| `models/`, `data/` | Networks, loaders and MNIST test images |
| `app.py`, `verify.py` | Web app and command-line verifier |
| `tests/` | Paper-example, soundness, MNIST and rotation tests |

The app's ERAN tab is optional and needs a separate build of [ERAN](https://github.com/eth-sri/ERAN);
see [ERAN_DEMO_GUIDE.md](ERAN_DEMO_GUIDE.md). Everything else works without it.

## Credits

DeepPoly and ERAN are by the SRI Lab, ETH Zurich. The MNIST network and test images come from the ERAN project
(Apache 2.0). The paper is distributed under CC BY-NC-SA 4.0.
