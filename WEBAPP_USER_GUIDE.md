# DeepPoly demo: how to run and present it

```bash
pip install -r requirements.txt
streamlit run app.py
```
Opens at http://localhost:8501. The theme (dark navy, teal and amber, same as the slides) comes from `.streamlit/config.toml`.
Put your name and course in the two lines at the top of `app.py` (`COURSE`, `PRESENTER`).

**Before the talk:** open the app once and click through tabs 3 and 4 with the images you plan to show.
Results are cached, so during the talk everything appears instantly.

**Presenter notes:** the toggle at the top right shows short speaking cues on every tab. Keep it off while projecting.

---

## Tabs (in talk order)

| Tab | Matches slides | What to do |
|---|---|---|
| 1 · Worked example | 7–10 | Click through *Setup → Layer 1 → Layer 2 → Layer 3 + proof*. Each step explains what DeepPoly computes. On the last step the right panel shows DeepPoly proving x₁₁ − x₁₂ > 0 (lower bound 1) while plain intervals fail (−1). Click any neuron to inspect its bounds and the back-substitution steps. |
| 2 · ReLU relaxation | 6 | Use the three preset buttons: tie (l = −2, u = 2), then u < \|l\| picks (b), u > \|l\| picks (c). Areas are shown under each plot. |
| 3 · MNIST | 13 (demo) | (1) image #0, ε = 0.02: DeepPoly proves it (margin +4.48), plain intervals fail (−14.56). (2) Move ε to 0.03: DeepPoly fails. Say "not proved ≠ unsafe". The right-hand chart shows the margin as ε grows. Image #8 is misclassified by the network. |
| 4 · Rotations | 11 | "±5°, 1 batch" fails; "±5°, 4 batches" proves every angle. The pixel bounds are sound (interval analysis of the rotation algorithm), not sampled. |
| 5 · ERAN & reference | – | Optional: runs the authors' ERAN tool through WSL on the same image, and holds a one-page summary of the definitions. |

## Numbers you can quote (this repository, measured)

* Worked example: every bound matches Figure 3 of the paper (x₇ ∈ [0, 3], x₁₁ ∈ [1, 5.5], margin ≥ 1).
* MNIST 3×50 net, first 10 test images: DeepPoly proves 9 of the 9 correctly classified images at ε = 0.01 and at ε = 0.02, and 3 at ε = 0.03. Plain intervals prove 1 at ε = 0.01 and none at ε = 0.02.
* Rotation ±5°, ε = 0: 1 batch proves none of the first 8 images; 4 batches prove all 8.
* One DeepPoly run on MNIST takes about 0.1 s in this Python engine.

## Troubleshooting

* Port busy: `streamlit run app.py --server.port 8502`
* ERAN button: needs WSL with ERAN built under `ERAN/` (see `ERAN_DEMO_GUIDE.md`). Without it the tab shows the error and the rest of the app is unaffected.
* Tests: `pytest` (15 tests, includes rotation-soundness checks).
