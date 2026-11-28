# Third-Party Licenses

This repository builds on top of several open-source and research-licensed
projects. You must comply with each project's license when using this code.

---

## HUGS — Human Gaussian Splats

- **Source:** https://github.com/apple/ml-hugs
- **License:** Apple Sample Code License (see `LICENSE`)
- **Terms:** Research / non-commercial use. Redistribution requires retaining
  Apple's copyright notice. You may NOT relicense HUGS code under MIT or any
  other open license.

---

## MDM — Human Motion Diffusion Model

- **Source:** https://github.com/GuyTevet/motion-diffusion-model
  (this pipeline uses the fork https://github.com/nahathaiw/motion-diffusion-model,
  which also contains DiP)
- **License:** MIT
- **Terms:** Free for research and commercial use with attribution.
- **Note:** MDM is NOT included in this repo. Clone the fork separately and point
  `--mdm_repo` at it.

---

## SMPL Body Model

- **Source:** https://smpl.is.tue.mpg.de/
- **License:** MPI Perceiving Systems Research License (non-commercial, research only)
- **Terms:** You must register at the SMPL website and download the model files
  yourself. Redistribution of SMPL weights (`.pkl` files) is **prohibited**.
  This is why `data/smpl/` is in `.gitignore`.

---

## AMASS / MPI MoSH Motion Data

- **Source:** https://amass.is.tue.mpg.de/
- **License:** Non-commercial research license
- **Terms:** Must be downloaded directly from the AMASS website after accepting
  their terms. Do NOT redistribute.

---

## NeuMan Dataset

- **Source:** https://github.com/apple/ml-neuman
- **License:** Apple Sample Code License
- **Terms:** Research / non-commercial use. Downloaded by `scripts/prepare_data_models.sh`.

---

## HiggsAudio v2 (TTS)

- **Source:** https://github.com/boson-ai/higgs-audio (optional; cloned separately)
- **License:** Apache License 2.0
- **Terms:** Free for research and commercial use with attribution.
- **Model weights:** Downloaded automatically from HuggingFace (`bosonai/higgs-audio-v2-*`)
  on first use. Subject to HuggingFace model card terms.

---

## Whisper (STT)

- **Source:** https://github.com/openai/whisper
- **License:** MIT
- **Terms:** Free for research and commercial use with attribution.

---

## diff-gaussian-rasterization

- **Source:** https://github.com/graphdeco-inria/diff-gaussian-rasterization
  (cloned into `submodules/diff-gaussian-rasterization/` by `scripts/conda_setup.sh`)
- **License:** Inria / MPI-IS Research License
- **Terms:** Non-commercial research use only.

---

## simple-knn

- **Source:** https://gitlab.inria.fr/bkerbl/simple-knn
  (cloned into `submodules/simple-knn/` by `scripts/conda_setup.sh`)
- **License:** Inria / MPI-IS Gaussian-Splatting License
- **Terms:** Non-commercial research use only.

---

## Ollama / Llama 3.2

- **Source:** https://ollama.com (runtime, MIT) and Meta's `llama3.2` weights
- **License:** Llama 3.2 Community License
- **Terms:** Weights are pulled by `ollama pull llama3.2`; use is subject to Meta's license.

---

## GStreamer

- **Source:** https://gstreamer.freedesktop.org (installed from conda-forge)
- **License:** LGPL-2.1
- **Note:** Not redistributed here; used only by `scripts/gst_stream_server.py`.

---

## MediaMTX

- **Source:** https://github.com/bluenviron/mediamtx
- **License:** MIT
- **Note:** The binary is downloaded separately; only `tools/mediamtx/mediamtx.yml` is in this repo.
