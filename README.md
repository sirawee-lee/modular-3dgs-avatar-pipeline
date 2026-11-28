<div align="center">

# Modular Neural Pipelines for Text-to-3DGS Avatar Generation

**System Implementation and Preliminary Optimization**

Napat Leesaksakul · Nahathai Wonganawat · Sirawee Wutinarongtrakul · Buachompoo Kaewchuay · Cheng-Hsin Hsu

*National Tsing Hua University, Hsinchu, Taiwan*

[ImmerCom '26](https://immersivecommconference.org/) · October 30, 2026 · Austin, Texas, USA

</div>

---

Say or type what a person should do, and get back a photorealistic **3D Gaussian Splatting avatar** performing that motion. No motion capture, no manual animation and no 3D expertise are needed. You can watch the result live in a browser while it renders.

```
 "uh, someone doing a happy dance"
        │
        ▼
 ① Speech-to-Text ─► ② LLM Normalization ─► ③ Motion Generation ─► ④ Coordinate Conversion ─► ⑤ 3DGS Rendering ─► video / live stream
    (Whisper)          (Ollama llama3.2)       (MDM or DiP)           (SMPL fit, Y-up → Z-up)     (HUGS)
```

Built on [HUGS: Human Gaussian Splats](https://github.com/apple/ml-hugs) (CVPR 2024) and [MDM: Human Motion Diffusion Model](https://github.com/GuyTevet/motion-diffusion-model).

## Contents

- [Highlights](#highlights)
- [How it works](#how-it-works)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Usage](#usage)
- [Command-line reference](#command-line-reference)
- [Outputs](#outputs)
- [Results from the paper](#results-from-the-paper)
- [Repository layout](#repository-layout)
- [Troubleshooting](#troubleshooting)
- [Citation](#citation)
- [License](#license)

## Highlights

- **Speech or text in, animated 3DGS avatar out**, run end to end by a single script.
- **LLM prompt normalization.** Casual speech such as *"can you do a dancing?"* is rewritten into a prompt that MDM understands, such as *"a person dancing"*.
- **Rotation connector.** MDM's Y-up motion is aligned with HUGS's Z-up world, so the avatar stands upright and faces the camera.
- **Live browser preview** over WebRTC while HUGS renders.
- **Low-latency mode.** Stages can overlap and stream motion frame by frame, using autoregressive DiP and analytic IK.
- **Built-in profiling** of time, CPU, memory, disk and GPU for every stage.
- **Keyframe subsampling**, which gives up to 4× less storage and streaming bandwidth.

## How it works

| # | Stage | Model / tool | Output |
|---|-------|--------------|--------|
| 1 | Speech-to-Text *(optional)* | OpenAI Whisper | raw transcript |
| 2 | LLM normalization | Ollama + `llama3.2` | `"a person <action>"` |
| 3 | Motion generation | MDM (default) or DiP | 22-joint skeleton motion |
| 4 | Coordinate conversion | SMPLify-3D or analytic IK, then rotation RX=+90°, RZ=+180° | SMPL parameters in HUGS space |
| 5 | 3DGS rendering | HUGS | frames, `result.mp4`, live stream |

The stages run in three conda environments (`hugs`, `mdm`, `gstreamer`). They pass data to each other through a small local broker, `scripts/gst_stream_server.py`, so intermediate results don't have to be written to disk. The same broker drives the live browser stream through [MediaMTX](https://github.com/bluenviron/mediamtx). See [docs/LIVE_STREAMING.md](docs/LIVE_STREAMING.md) for the design.

## Installation

**Tested on:** Ubuntu 20.04/22.04, an NVIDIA RTX 3080 Ti (≥10 GB VRAM recommended), CUDA 11.8 toolkit, and ≥32 GB RAM. Allow ≥50 GB of disk if you export per-frame PLY files.

### 1. Clone the two repositories

```bash
git clone https://github.com/sirawee-lee/modular-3dgs-avatar-pipeline.git
git clone https://github.com/nahathaiw/motion-diffusion-model.git
ln -s "$(pwd)/motion-diffusion-model" ~/motion-diffusion-model   # default --mdm_repo location
```

> Use the **`nahathaiw/motion-diffusion-model` fork**, not upstream MDM. The fork adds the streaming and pipeline-bus scripts this repo calls (`sample/extract_smpl_params.py`, `sample/stream_smpl_converter.py`).

### 2. `hugs` environment (rendering and orchestration)

```bash
cd modular-3dgs-avatar-pipeline
source scripts/conda_setup.sh
```

This creates the `hugs` env (Python 3.8, PyTorch 1.13.1, pytorch3d). It also builds the CUDA Gaussian-splatting kernels into `submodules/`, installs `requirements.txt`, and installs the `ollama` client.

### 3. `mdm` environment (motion generation)

```bash
cd ../motion-diffusion-model
conda env create -f environment.yml && conda activate mdm
pip install -e .
bash prepare/download_smpl_files.sh
bash prepare/download_glove.sh
```

Download the 50-step HumanML3D checkpoint from [Google Drive](https://drive.google.com/file/d/1cfadR1eZ116TIdXK7qDX1RugAerEiJXr/view) and place it at `save/humanml_enc_512_50steps/model000750000.pt`.
*Optional:* `--mdm-model dip` additionally needs the DiP checkpoint at `save/DiP_no-target_10steps_context20_predict40/model000600343.pt`.

### 4. `gstreamer` environment and MediaMTX (pipeline broker and live stream)

```bash
conda create -n gstreamer -c conda-forge python=3.10 pygobject \
    gstreamer gst-plugins-base gst-plugins-good gst-plugins-bad gst-rtsp-server
```

Download a [MediaMTX release](https://github.com/bluenviron/mediamtx/releases) (tested with v1.21.0) and put the `mediamtx` binary in `tools/mediamtx/`. The config file is already in the repo.

### 5. Ollama (LLM normalization)

```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama pull llama3.2
```

### 6. SMPL body model

Register at [smpl.is.tue.mpg.de](https://smpl.is.tue.mpg.de) and download **SMPL for Python**. Then:

```bash
mkdir -p data/smpl
cp <smpl>/models/basicmodel_neutral_lbs_10_207_0_v1.1.0.pkl data/smpl/SMPL_NEUTRAL.pkl
cp <smpl>/models/basicmodel_m_lbs_10_207_0_v1.1.0.pkl       data/smpl/SMPL_MALE.pkl
cp <smpl>/models/basicmodel_f_lbs_10_207_0_v1.1.0.pkl       data/smpl/SMPL_FEMALE.pkl
```

### 7. NeuMan scenes and pretrained HUGS models

```bash
source scripts/prepare_data_models.sh
```

This downloads 6 scenes (`bike citron jogging lab parkinglot seattle`) into `data/neuman/dataset/` and their HUGS checkpoints into `output/pretrained_models/`.

### 8. *(Optional)* Speech input and output

```bash
conda activate hugs
pip install openai-whisper sounddevice scipy                      # speech-to-text
git clone https://github.com/boson-ai/higgs-audio && pip install -e higgs-audio   # text-to-speech readback
```

## Quick start

```bash
cd modular-3dgs-avatar-pipeline
conda activate hugs

# 1. Start the broker and the stream server. Required for every run; safe to re-run.
./scripts/start_streaming.sh

# 2. Optional: open http://127.0.0.1:9080/hugs_stream to watch live

# 3. Generate an avatar
python scripts/run_text2hugs.py \
  --prompt "a person jumps" \
  --out_root ./output_text2hugs \
  --scene bike --center --stream-live
```

The video is written to `output_text2hugs/<timestamp>_a_person_jumps/final/result.mp4`.

## Usage

**From speech:**

```bash
python scripts/run_text2hugs.py --audio-file audio_inputs/8wave.mp3 --out_root ./output_text2hugs --center  # recorded clip
python scripts/run_text2hugs.py --speech-input  --out_root ./output_text2hugs --center   # local microphone
python scripts/run_text2hugs.py --browser-input --out_root ./output_text2hugs --center   # record in a browser at :9876 (for SSH/VNC sessions)
```

Sample clips are in `audio_inputs/`. Add `--speech-output` to have the result read aloud with HiggsAudio v2.

**Low-latency mode.** Stages start together and stream motion frame by frame:

```bash
python scripts/run_text2hugs.py --audio-file audio_inputs/5walk.mp3 --out_root ./output_text2hugs \
  --center --stream-live --stream-only \
  --overlap --frame-pipeline --mdm-model dip --smpl-method ik
```

**Keyframe subsampling (paper Table 5):**

```bash
python scripts/run_text2hugs.py --prompt "a person jumps" --out_root ./output_text2hugs --subsample-k 4 --save_ply
```

**Other options:** `--scene citron` changes the background, `--orbit-camera` circles the camera around the avatar, and `--dry_run` prints the commands without running them.
`scripts/run_experiment.sh [audio] [extra flags]` runs the benchmarking setup we used: audio input, live stream only.

## Command-line reference

Run `python scripts/run_text2hugs.py --help` for the full list.

<details>
<summary><b>Input and prompt</b></summary>

| Flag | Default | Description |
|------|---------|-------------|
| `--prompt` | – | Text prompt. Omit when using speech input. |
| `--audio-file PATH` | – | Transcribe a recorded audio file. |
| `--speech-input` | off | Record from the local microphone (`--record-duration`, default 8 s; `--alsa-device`). |
| `--browser-input` | off | Record from a web page instead (`--browser-port`, default 9876). |
| `--whisper-model` | `base` | `tiny` / `base` / `small` / `medium` / `large` |
| `--refine-prompt` | off | Extra LLM rewrite on top of the default normalization. |
| `--ollama-model` | `llama3.2` | Ollama model used for normalization. |
| `--speech-output` / `--tts-save-wav PATH` | off | Read the result aloud with HiggsAudio v2, or save the audio to a file. |

</details>

<details>
<summary><b>Motion and placement</b></summary>

| Flag | Default | Description |
|------|---------|-------------|
| `--mdm-model` | `mdm` | `mdm`, or `dip` (autoregressive; requires `--frame-pipeline`). |
| `--seed` / `--steps` | `10` / `50` | MDM seed and diffusion steps. |
| `--smpl-method` | `smplify` | `smplify` (~15 mm joint error, ~0.5 s/frame) or `ik` (~17–22 mm, ~1 ms/frame). |
| `--smpl-iters` | `150` | SMPLify iterations; 25–50 gave the same accuracy in our tests. |
| `--smpl-window` / `--smpl-warm-iters` | `16` / `16` | SMPLify batching in `--frame-pipeline` mode. |
| `--center` | off | Zero-centre the root translation. |
| `--tx` / `--ty` / `--tz` | `0` / `0` / `1.0` | Offsets after centring (`--tz` is depth in front of the camera). |
| `--ground` | `1.0` | Snap the lowest foot height to this value. |

</details>

<details>
<summary><b>Rendering and output</b></summary>

| Flag | Default | Description |
|------|---------|-------------|
| `--scene` | `bike` | `bike` / `citron` / `jogging` / `lab` / `parkinglot` / `seattle` |
| `--bg_color` | `white` | Background for human-only renders. |
| `--save_ply` | off | Export per-frame Gaussian splats (~100 MB per frame). |
| `--subsample-k` | `1` | Keep every k-th frame (`1`, `2` or `4`). |
| `--orbit-camera` / `--orbit-dist` | off / `3.0` | Circle the camera around the avatar. |
| `--stream-live` | off | Live WebRTC preview at `http://127.0.0.1:9080/hugs_stream`. |
| `--stream-only` | off | Stream only; write no PNG, PLY or MP4 files. |
| `--stream-host` / `--stream-port` | `127.0.0.1` / `9977` | Address of the broker. |

</details>

<details>
<summary><b>Performance and pipeline</b></summary>

| Flag | Default | Description |
|------|---------|-------------|
| `--overlap` | off | Start MDM and HUGS at t=0 so model loading overlaps the earlier stages. |
| `--frame-pipeline` | off | Stream stages 3→4→5 frame by frame (requires `--overlap`). |
| `--save-intermediate` | off | Also save the stage-4 `.npz` files to disk so they can be reused. |
| `--dry_run` | off | Print the commands without running them. |

</details>

<details>
<summary><b>Paths</b> (defaults assume the layout from the installation steps)</summary>

| Flag | Description |
|------|-------------|
| `--mdm_repo` | MDM fork checkout (default `~/motion-diffusion-model`). |
| `--hugs_repo` | This repository. |
| `--mdm_py` / `--hugs_py` | Python interpreters of the `mdm` and `hugs` conda envs. |

</details>

## Outputs

```
output_text2hugs/<timestamp>_<prompt>/
├── final/result.mp4             # rendered video (not written with --stream-only)
├── final/anim_ply/              # per-frame splats (only with --save_ply)
├── mdm_out/                     # MDM output and logs
├── smpl_npz/, rotated_npz/      # stage-4 motion files (only with --save-intermediate)
├── hugs_logs/
│   ├── hugs.log
│   └── frame_timing.csv         # render timing for every frame
├── benchmark_timing.{csv,json}  # per-stage time, CPU, RAM, I/O and GPU usage
└── run_record.json              # all parameters of the run
```

## Results from the paper

<details open>
<summary><b>LLM prompt normalization (Table 3)</b>: cosine similarity of <code>all-MiniLM-L6-v2</code> embeddings</summary>

| Raw Whisper transcript | Normalized prompt | Similarity |
|---|---|---|
| generate a person jumping | a person jumping | 0.854 |
| show me someone running | a person running | 0.683 |
| show me a young man do a squat | a person doing a squat | 0.696 |
| can you do a dancing? | a person dancing | 0.688 |
| uh, like someone kind of doing a happy dance | a person doing a happy dance | 0.704 |
| like, you know, someone stretching their arms | a person stretching their arms | 0.792 |
| **Average** | | **0.736** |

</details>

<details>
<summary><b>Coordinate alignment (Table 4)</b></summary>

| r_x | r_z | Result |
|---|---|---|
| 0° | 90° | lying on side |
| +90° | 0° | standing, facing away |
| 0° | +180° | lying on side |
| **+90°** | **+180°** | **standing, facing the camera ✓** |

</details>

<details>
<summary><b>Pipeline latency (Figure 5, RTX 3080 Ti)</b></summary>

| Stage | Mean time | Share |
|---|---|---|
| MDM motion generation | 13.6 s | 3.1 % |
| SMPL parameter extraction | 49.6 s | 11.2 % |
| Coordinate rotation | 0.15 s | <1 % |
| HUGS rendering | 369.6 s | **83.2 %** |
| Video and PLY export | 11.2 s | 2.5 % |
| **Total** | **≈444 s** | |

Since the paper, stage overlap, per-frame streaming and dropping an unused preview render have sped things up. On the same GPU, one audio clip run with `--overlap --frame-pipeline` took **≈44 s end to end**.

</details>

<details>
<summary><b>Storage and streaming under keyframe subsampling (Table 5)</b>: 120 frames at 20 fps, ≈101.7 MB per frame</summary>

| k | Frames | Size | Render time | Bandwidth |
|---|---|---|---|---|
| 1 | 120 | 12.2 GB | 570.5 s | 16.3 Gbps |
| 2 | 60 | 6.1 GB | 215.0 s | 8.1 Gbps |
| **4** | **30** | **3.0 GB** | **124.3 s** | **≈4.0 Gbps** |

</details>

## Repository layout

```
├── scripts/
│   ├── run_text2hugs.py          # ★ end-to-end pipeline
│   ├── speech_io.py              # Whisper STT, LLM normalization, HiggsAudio TTS
│   ├── rotate_hugs_motion_v2.py  # MDM → HUGS coordinate rotation
│   ├── gst_stream_server.py      # broker for stage hand-off and the live stream
│   ├── pipeline_bus.py           # client used by the stages to talk to the broker
│   ├── pipeline_profiling.py     # per-stage timing and resource sampling
│   ├── start_streaming.sh        # starts the broker and MediaMTX
│   ├── run_experiment.sh         # benchmarking wrapper
│   ├── evaluate*.py, benchmark_root_drift.py
│   ├── plot_*.py                 # paper figures
│   └── conda_setup.sh, prepare_data_models.sh
├── hugs/                         # HUGS model code (from apple/ml-hugs, with streaming additions)
├── cfg_files/                    # HUGS configs
├── tools/mediamtx/               # MediaMTX config (binary downloaded separately)
├── audio_inputs/                 # sample speech prompts
├── data/custom_motions/          # sample motion files
├── figs/                         # generated figures
├── docs/LIVE_STREAMING.md        # live-stream design notes
├── main.py                       # HUGS entry point
└── benchmark_gaussians.py, export_hugs_to_ply.py, compose_multiple_humans.py
```

## Troubleshooting

| Symptom | Fix |
|---|---|
| `❌ Pipeline bus/broker not reachable` | Run `./scripts/start_streaming.sh`. Its logs are in `logs/`. |
| `Path data/smpl/SMPL_NEUTRAL.pkl does not exist` | Install the SMPL files (installation step 6). |
| `❌ MDM repository not found` | Create the `~/motion-diffusion-model` symlink, or pass `--mdm_repo`. |
| `hugs_smpl_original.npz not produced` | Check `mdm_out/extract_smpl.log`, and make sure you cloned the MDM **fork**. |
| `No module named 'ollama'` / LLM step fails | `pip install ollama` in `hugs`, then check that `ollama list` shows `llama3.2`. |
| `--speech-input requires openai-whisper` | Install the speech dependencies (installation step 8). |
| Avatar lying down or facing away | The RX=+90°, RZ=+180° rotation was skipped or applied twice. Check `rotated_npz/rotate.log`. |
| Browser stream stays black or "not found" | See [docs/LIVE_STREAMING.md](docs/LIVE_STREAMING.md#troubleshooting). |

## Citation

```bibtex
@inproceedings{leesaksakul2026modular,
  title     = {Modular Neural Pipelines for Text-to-3DGS Avatar Generation:
               System Implementation and Preliminary Optimization},
  author    = {Leesaksakul, Napat and Wonganawat, Nahathai and
               Wutinarongtrakul, Sirawee and Kaewchuay, Buachompoo and
               Hsu, Cheng-Hsin},
  booktitle = {Proceedings of the 1st International Workshop on
               Immersive Communication (ImmerCom '26)},
  year      = {2026},
  address   = {Austin, Texas, USA},
  month     = {October}
}
```

Please also cite [HUGS](https://arxiv.org/abs/2311.17910) and [MDM](https://arxiv.org/abs/2209.14916):

```bibtex
@inproceedings{kocabas2024hugs,
  title     = {{HUGS}: Human Gaussian Splats},
  author    = {Kocabas, Muhammed and Chang, Jen-Hao Rick and Gabriel, James and Tuzel, Oncel and Ranjan, Anurag},
  booktitle = {CVPR},
  year      = {2024}
}

@article{tevet2022human,
  title   = {Human Motion Diffusion Model},
  author  = {Tevet, Guy and Raab, Sigal and Gordon, Brian and Shafir, Yonatan and Cohen-Or, Daniel and Bermano, Amit Hacohen},
  journal = {arXiv preprint arXiv:2209.14916},
  year    = {2022}
}
```

## License

| Component | License |
|---|---|
| Pipeline code (`scripts/`) | MIT, see [LICENSE_PIPELINE](LICENSE_PIPELINE) |
| HUGS code (`hugs/`) | Apple Sample Code License, see [LICENSE](LICENSE) |
| Gaussian-splatting kernels, SMPL | Non-commercial research use only |
| Everything else | See [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) |

**Acknowledgements:** [HUGS](https://github.com/apple/ml-hugs), [MDM](https://github.com/GuyTevet/motion-diffusion-model), [Whisper](https://github.com/openai/whisper), [Ollama](https://ollama.com), [HiggsAudio](https://github.com/boson-ai/higgs-audio), [MediaMTX](https://github.com/bluenviron/mediamtx), [SMPL](https://smpl.is.tue.mpg.de/).
