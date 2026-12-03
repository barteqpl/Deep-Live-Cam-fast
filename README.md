<h1 align="center">Deep-Live-Cam-fast 1.1.0</h1>

<p align="center">
  Real-time face swap and video deepfake with a single click and only a single image.
</p>

<p align="center">
<a href="https://trendshift.io/repositories/11395" target="_blank"><img src="https://trendshift.io/api/badge/repositories/11395" alt="hacksider%2FDeep-Live-Cam | Trendshift" style="width: 250px; height: 55px;" width="250" height="55"/></a>
</p>

<p align="center">
  <img src="media/demo.gif" alt="Demo GIF" width="800">
</p>

## Fast edition — what's different in this fork

This fork optimizes the **live webcam pipeline for Apple Silicon**. Version 1.1.0
was developed and measured on an **Apple M4 Pro (48 GB), macOS 26,
onnxruntime 1.27 (CoreML EP), Python 3.11**.

### Version 1.1.0

**HyperSwap 1b live: 18.5 → 47.6 FPS (+157%)** in the headless live-pipeline
benchmark (`benchmarks/bench_live.py`, 960x540, 120 frames), against 1.0.4
on the same machine. In a real session the preview runs at the camera's 30 FPS
cap.

| Suite (bench_live, 960x540) | 1.0.4 | 1.1.0 | Change |
|---|---|---|---|
| HyperSwap 1b, pipelined pool (live default) | 18.54 FPS | 47.59 FPS | +157% |
| HyperSwap 1b, serial | 16.11 FPS | 36.72 FPS | +128% |
| SimSwap 256 (default model) | 34.63 FPS | 34.94 FPS | +0.9% (unchanged) |

How it was measured: 1.0.4 and 1.1.0 are separate checkouts, run interleaved
(ABBA order, 6 pairs per suite, each run a fresh process, one warm-up run per
side). The table shows medians. Frame-time spread (p95/p50) of the pool went
from 1.12 to 1.10. The swapped frame differs from 1.0.4 only by fp16 rounding
(PSNR 75.5 dB). The numbers are for this machine only; other Macs will differ.

What changed:

- **The whole HyperSwap graph now runs inside CoreML.** HyperSwap's AdaIN
  blocks use `Expand(style, Shape(x))` before a broadcasting `Mul`/`Add`.
  The CoreML EP cannot run an `Expand` with a runtime shape, so 42 nodes fell
  back to the CPU, and the graph was split into 2 partitions with copies
  between them. A new load-time pass (`modules/onnx_optimize.py`,
  `_drop_broadcast_expand`) removes those no-op `Expand` nodes, which leaves
  one partition. Raw inference: 32.2 → 18.9 ms. The rewritten model is cached
  as `<model>_coreml.onnx` (written atomically).
- **HyperSwap runs on the GPU instead of the Neural Engine** (live pool and
  serial path). After the change above, the GPU is the faster unit in the live
  pipeline. `--dual-session` still adds a second session, which is now the ANE
  one (opt-in, off by default).
- **Paced output (jitter buffer).** Frames from the pipelined pool finish
  unevenly, because a detection frame takes longer than a tracked frame.
  `modules/pacing.py` emits them on a steady cadence from its own thread, at
  most 3 frames deep. This adds a few ms of latency and costs no throughput.
  After a pause in the stream the cadence estimate restarts instead of
  drifting.
- **Fixed: the app froze when switching the model during Live.** Worker
  threads called Tk (status label, `ROOT.after`, `StringVar.get`) while the
  main thread waited for the model lock. Workers now only enqueue, and the Tk
  main thread applies the updates.
- **Quiet console on macOS.** At startup the console no longer shows:
  - the five `GetPrototype` protobuf errors (TensorFlow is no longer imported at
    startup on macOS; it only set CUDA memory growth);
  - OpenCV `out device of bound` and Orbbec SDK / OBSENSOR camera-probe noise
    (camera probing and capture use AVFoundation only);
  - insightface's per-model prints.
- **Safer model downloads.** TLS is verified with the certifi CA bundle
  (before, certificate checks were turned off on macOS). Downloads go to `<file>.part`
  and are renamed only when complete, so an interrupted download no longer
  leaves a broken model.
- **Fixes ported from upstream Deep-Live-Cam:**
  - face-cluster count bounded by the available embeddings, and empty
    clusters skipped (map faces);
  - video frame seek clamped to the clip length;
  - fps fallback when ffprobe fails;
  - the face analyser is published only after it is fully prepared;
  - Live picks up a new source image without a restart, and an unreadable
    source no longer crashes the processing thread;
  - WebP accepted as image input;
  - map faces on a video works again when Start is pressed a second time
    (frames are extracted again instead of reading an emptied temp folder).
- **Dependency updates with security fixes:** Pillow 11.1.0 -> 13.0.0 and
  onnx 1.18.0 -> 1.22.0 (both had published CVEs). The graph pass gives
  byte-identical models with the new onnx.
- The window title and `--version` show this fork's own name and version
  (`Deep-Live-Cam-fast 1.1.0`).
- **CUDA: models no longer fall back to the CPU silently.** With some cuDNN
  builds (seen: cuDNN 9.27, which `import torch` loads, on a Tesla T4) the
  default exhaustive conv-algorithm search finds no engine for some layers,
  and onnxruntime quietly moved the face recognizer and SimSwap to the CPU
  (recognizer ~200 ms, SimSwap ~610 ms per run). Each CUDA session now runs
  one test inference at load and, if needed, switches to another conv search
  and stays on the GPU (recognizer 17 ms, SimSwap 64 ms). Headless video swap
  on a Kaggle T4 (84 frames, 960x540, inswapper/SimSwap/HyperSwap): 0.4-0.8
  frames/s before, 3.4-4.9 with the fix in Kaggle's own environment, and
  7.3-8.2 after a clean `pip install -r requirements.txt` or
  `requirements-cuda12.txt` (torch and onnxruntime then share one cuDNN).
- **CUDA: current onnxruntime, older GPUs still supported.**
  `requirements.txt` now installs `onnxruntime-gpu` 1.32 (CUDA 13, driver
  580+, RTX 20xx/T4 or newer) with CUDA and cuDNN from pip. Older GPUs and
  drivers use `requirements-cuda12.txt` (1.26, CUDA 12). At startup the app
  loads the pip CUDA libraries and checks that the CUDA provider really
  starts; if not, it prints the reason and the file to install.
- **CUDA / Linux / Windows:** the pipelined pool and the graph pass are
  CoreML-only. On other execution providers, Live keeps the serial path with
  the user's providers. (Before, the pool could start CoreML sessions on a CUDA
  machine and silently run on the CPU.)

Version 1.0.4:

- **Cleaner blending** — the paste-back mask is a narrow, strongly-feathered
  core-face ellipse that excludes the ears (no more ghost "ear on ear" when
  source/target face widths differ) and stays above the neck to avoid jawline
  seams. Model-generated masks (HyperSwap/HiFiFace) are intersected with it.
- **LAB color transfer** (`color_correction`, on by default) matches the
  swapped face's skin tone to the target region, removing the discolored-patch
  look on large frontal faces. ~3 ms/frame; toggle off if unwanted.
- **Quiet console** — benign CoreML/ANE fallback diagnostics (the
  `E5RT ... unbounded dimension` / `ANECCompile FAILED` spam that appeared on
  model switch and at exit) are filtered from stderr; real errors still show.

Version 1.0.3:

- **SimSwap 256 as the default model** — fastest and visually strongest in our
  live tests: **35 FPS** in the headless pipeline benchmark (960x540).
- **HyperSwap routed to the Neural Engine**: the highest-quality model ran at
  ~6 FPS on GPU; on the ANE its inference drops from 137.5 to 46.6 ms
  (PSNR 58.5 dB vs GPU — indistinguishable), lifting the pipeline to
  **17 FPS**. Detection stays on GPU, so the two no longer compete.
- **Cached crossface identity latent** (SimSwap/HiFiFace) — the embedding
  converter now runs once per source face instead of every frame.
- **ROI paste-back for all 256px models** — warp + mask + blend touch only the
  face bounding box instead of the full frame.

Carried over from 1.0.2:

- **onnxruntime 1.27** on macOS: the CoreML EP runs the whole inswapper graph
  as a single partition (1.19 shattered it into 16 partitions with CPU
  fallbacks) — raw inference dropped from 68 ms to 46 ms per frame.
- **fp16 inswapper by default on Apple Silicon**: halves per-inference weight
  traffic (264 MB vs 528 MB) on unified memory — 37.5 ms inference. Output is
  visually identical to fp32 (PSNR 60 dB, max pixel diff 1/255).
- **ROI paste-back**: warp + mask + blend run only in the face bounding box
  instead of the full frame, plus removal of several full-frame copies per
  frame in the hot path.
- **Detection-only fast path in live mode**: the target face needs bbox+kps
  only; the unused ArcFace embedding is skipped (13.8 -> 9 ms per detection
  frame, full detection every 3rd frame with LK optical-flow tracking between).
- **Face tracker + detection interval, face enhancer routing, soft ellipse
  masks** and other live-path optimizations from earlier 1.0.x releases.

Net effect on the reference clip (960x540): **12.9 -> 22.7 FPS** in the
headless pipeline benchmark, with no quality regression. See
[`benchmarks/`](benchmarks/README.md) for the harness, methodology, and how to
re-tune CoreML provider settings after future onnxruntime upgrades.

The default model is **SimSwap 256** (faster and visually better on Apple
Silicon per our measurements); `inswapper_128` (fp16 on Apple Silicon) remains
available via `--swapper-model inswapper`. The model dropdown in the UI applies
to the current session only.

##  Disclaimer

This deepfake software is designed to be a productive tool for the AI-generated media industry. It can assist artists in animating custom characters, creating engaging content, and even using models for clothing design.

We are aware of the potential for unethical applications and are committed to preventative measures. A built-in check prevents the program from processing inappropriate media (nudity, graphic content, sensitive material like war footage, etc.). We will continue to develop this project responsibly, adhering to the law and ethics. We may shut down the project or add watermarks if legally required.

- Ethical Use: Users are expected to use this software responsibly and legally. If using a real person's face, obtain their consent and clearly label any output as a deepfake when sharing online.

- Content Restrictions: The software includes built-in checks to prevent processing inappropriate media, such as nudity, graphic content, or sensitive material.

- Legal Compliance: We adhere to all relevant laws and ethical guidelines. If legally required, we may shut down the project or add watermarks to the output.

- User Responsibility: We are not responsible for end-user actions. Users must ensure their use of the software aligns with ethical standards and legal requirements.

By using this software, you agree to these terms and commit to using it in a manner that respects the rights and dignity of others.

Users are expected to use this software responsibly and legally. If using a real person's face, obtain their consent and clearly label any output as a deepfake when sharing online. We are not responsible for end-user actions.

## Exclusive v2.7 RC6 Quick Start - Pre-built (Windows/Mac Silicon/CPU)

  <a href="https://deeplivecam.net/index.php/quickstart"> <img src="media/Download.png" width="285" height="77" />

##### This is the fastest build you can get if you have a discrete NVIDIA or AMD GPU, CPU or Mac Silicon, And you'll receive special priority support. 2.7 beta is the best you can have with 30+ extra features than the open source version.
 
###### These Pre-builts are perfect for non-technical users or those who don't have time to, or can't manually install all the requirements with all the optimizations needed. Fully optimized to any hardware you use.

## TLDR; Live Deepfake in just 3 Clicks
![easysteps](https://github.com/user-attachments/assets/af825228-852c-411b-b787-ffd9aac72fc6)
1. Select a face
2. Select which camera to use
3. Press live!

---

## 🚀 High-Performance Optimizations & New Features (Deep-Live-Cam-fast-1.0)

This version contains key speed and visual optimizations for real-time performance, particularly on **Apple Silicon (M4 Pro)**:

*   **256px Swapping Models (CoreML)**: Added support for **SimSwap 256**, **HiFiFace 256**, and **HyperSwap 256** models with optimized CoreML execution, yielding up to **24 FPS** on Mac Silicon.
*   **Fast Crop Mask Caching**: Erosion and Gaussian blur of the blending mask are pre-computed in the crop space and cached. This drops post-processing overhead from ~15ms to **<0.1ms**, completely fixing edge/border outline artifacts around the head.
*   **UDP Live Video Streaming**: Low-latency video streaming to a UDP port (`--stream-udp PORT`) for direct VLC or network preview.
*   **Automatic Model Downloader**: Missing swapper models (including embedding converter ONNX files like `crossface_hififace.onnx` and `crossface_simswap.onnx`) are automatically downloaded from Hugging Face on startup.

For benchmarks and detailed model recommendations, see the [DOCS_MODELS.md](DOCS_MODELS.md) file.

---

## Features & Uses - Everything is in real-time

### Mouth Mask

**Retain your original mouth for accurate movement using Mouth Mask**

<p align="center">
  <img src="media/ludwig.gif" alt="resizable-gif">
</p>

### Face Mapping

**Use different faces on multiple subjects simultaneously**

<p align="center">
  <img src="media/streamers.gif" alt="face_mapping_source">
</p>

### Your Movie, Your Face

**Watch movies with any face in real-time**

<p align="center">
  <img src="media/movie.gif" alt="movie">
</p>

### Live Show

**Run Live shows and performances**

<p align="center">
  <img src="media/live_show.gif" alt="show">
</p>

### Memes

**Create Your Most Viral Meme Yet**

<p align="center">
  <img src="media/meme.gif" alt="show" width="450"> 
  <br>
  <sub>Created using Many Faces feature in Deep-Live-Cam</sub>
</p>

### Omegle

**Surprise people on Omegle**

<p align="center">
  <video src="https://github.com/user-attachments/assets/2e9b9b82-fa04-4b70-9f56-b1f68e7672d0" width="450" controls></video>
</p>

## Installation (Manual)

**Please be aware that the installation requires technical skills and is not for beginners. Consider downloading the quickstart version.**

<details>
<summary>Click to see the manual installation process</summary>

### 📦 Prerequisites & System Setup

Ensure you have the following installed on your system before proceeding:

*   **Python**: Version **3.11** is highly recommended (mandatory for macOS CoreML compatibility).
*   **Git** & **Pip**
*   **FFmpeg**: Required for video processing and live UDP streaming.
    *   *macOS*: `brew install ffmpeg`
    *   *Windows*: `choco install ffmpeg` or download from [ffmpeg.org](https://ffmpeg.org)
    *   *Linux*: `sudo apt install ffmpeg`

---

### 1. Clone the Repository

Clone this optimized version of the project:

```bash
git clone https://github.com/barteqpl/Deep-Live-Cam-fast.git
cd Deep-Live-Cam-fast
```

For a faster download without full git history (recommended if you just want
to run the app), use a shallow clone:

```bash
git clone --depth 1 https://github.com/barteqpl/Deep-Live-Cam-fast.git
```

---

### 2. Set Up Virtual Environment

We strongly recommend using a virtual environment (`venv`) to avoid package dependency conflicts.

**macOS & Linux:**
```bash
python3.11 -m venv venv
source venv/bin/activate
```

**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

---

### 3. Install Dependencies

Install the core dependencies:

```bash
pip install -r requirements.txt
```

*Note on GFPGAN/BasicSR issues*: If you get build/installation errors for `BasicSR` or `GFPGAN`, run:
```bash
pip install git+https://github.com/xinntao/BasicSR.git@master
pip uninstall gfpgan -y
pip install git+https://github.com/TencentARC/GFPGAN.git@master
```

---

### 4. Models Setup

1.  Download [GFPGANv1.4](https://huggingface.co/hacksider/deep-live-cam/resolve/main/GFPGANv1.4.onnx) and place it in the `models/` directory.
2.  **Auto-downloading swappers**: All other swapping models (e.g. `simswap_256.onnx`, `hififace_unofficial_256.onnx`, `hyperswap_1a_256.onnx`) and their corresponding embedding converters (`crossface_*.onnx`) are automatically downloaded from Hugging Face on the first run of the application when selected.

For details on the swapper models, see [DOCS_MODELS.md](DOCS_MODELS.md).

---

### 5. Configure GPU Acceleration & CoreML

Choose the acceleration provider matching your hardware:

#### 🍏 Apple Silicon (M1/M2/M3/M4) — CoreML (Neural Engine)

1.  Ensure you are using Python 3.11 and have installed the `python-tk@3.11` package for GUI:
    ```bash
    brew install python-tk@3.11
    ```
2.  No extra packages needed: the official `onnxruntime` from
    `requirements.txt` (1.27.0) ships the CoreML execution provider natively
    on Apple Silicon.

    > Do **not** install the legacy `onnxruntime-silicon` package — it was a
    > third-party build for the pre-arm64 era, is stuck at 1.16, and would
    > reintroduce the CoreML graph-partitioning slowdown this fork removed
    > (see [`benchmarks/`](benchmarks/README.md)).
3.  Run the application:
    ```bash
    python run.py --execution-provider coreml
    ```

#### 🟢 Nvidia — CUDA Acceleration

1.  `pip install -r requirements.txt` installs `onnxruntime-gpu` 1.32 with
    CUDA 13 and cuDNN 9 from pip, so no CUDA Toolkit install is needed. It
    needs NVIDIA driver 580+ and a Turing (RTX 20xx, T4) or newer GPU.
2.  Older GPU (GTX 9xx/10xx, Volta) or driver below 580: install the CUDA 12
    build instead (`onnxruntime-gpu` 1.26, the last one built for CUDA 12):
    ```bash
    pip uninstall -y onnxruntime-gpu
    pip install -r requirements-cuda12.txt
    ```
    At startup the app loads the pip CUDA libraries and checks that the CUDA
    provider really starts. If it does not, it says why and which file to
    install, instead of silently running on the CPU.
3.  Run the application:
    ```bash
    python run.py --execution-provider cuda
    ```

#### 🔵 Windows — DirectML Acceleration (AMD/Intel/Nvidia)

1.  Install DirectML ONNX runtime:
    ```bash
    pip uninstall onnxruntime onnxruntime-directml
    pip install onnxruntime-directml==1.21.0
    ```
2.  Run the application:
    ```bash
    python run.py --execution-provider directml
    ```

</details>

## Usage

**1. Image/Video Mode**

-   Execute `python run.py`.
-   Choose a source face image and a target image/video.
-   Click "Start".
-   The output will be saved in a directory named after the target video.

**2. Webcam Mode**

-   Execute `python run.py`.
-   Select a source face image.
-   Click "Live".
-   Wait for the preview to appear (10-30 seconds).
-   Use a screen capture tool like OBS to stream.
-   To change the face, select a new source image.

## Download all models in this huggingface link
- [**Download models here**](https://huggingface.co/hacksider/deep-live-cam/tree/main)

## Command Line Arguments (Unmaintained)

```
options:
  -h, --help                                               show this help message and exit
  -s SOURCE_PATH, --source SOURCE_PATH                     select a source image
  -t TARGET_PATH, --target TARGET_PATH                     select a target image or video
  -o OUTPUT_PATH, --output OUTPUT_PATH                     select output file or directory
  --frame-processor FRAME_PROCESSOR [FRAME_PROCESSOR ...]  frame processors (choices: face_swapper, face_enhancer, ...)
  --keep-fps                                               keep original fps
  --keep-audio                                             keep original audio
  --keep-frames                                            keep temporary frames
  --many-faces                                             process every face
  --map-faces                                              map source target faces
  --mouth-mask                                             mask the mouth region
  --swapper-model {inswapper,hififace,simswap,hyperswap}   select face swapper model (default: simswap)
  --video-encoder {libx264,libx265,libvpx-vp9}             adjust output video encoder
  --video-quality [0-51]                                   adjust output video quality
  --live-mirror                                            the live camera display as you see it in the front-facing camera frame
  --live-resizable                                         the live camera frame is resizable
  --stream-udp STREAM_UDP                                  stream live output over UDP (e.g. 127.0.0.1:5000 or 5000)
  --disable-interpolation                                  disable temporal frame interpolation/smoothing
  --interpolation-weight INTERPOLATION_WEIGHT              blend weight for current frame in temporal smoothing (0.0-1.0)
  --sharpness SHARPNESS                                    sharpness enhancement factor for swapped face (0.0-1.0+)
  --max-memory MAX_MEMORY                                  maximum amount of RAM in GB
  --execution-provider {cpu} [{cpu} ...]                   available execution provider (choices: cpu, ...)
  --execution-threads EXECUTION_THREADS                    number of execution threads
  -v, --version                                            show program's version number and exit
```

Looking for a CLI mode? Using the -s/--source argument will make the run program in cli mode.

## Press

 - [**Ars Technica**](https://arstechnica.com/information-technology/2024/08/new-ai-tool-enables-real-time-face-swapping-on-webcams-raising-fraud-concerns/) - *"Deep-Live-Cam goes viral, allowing anyone to become a digital doppelganger"*
 - [**Yahoo!**](https://www.yahoo.com/tech/ok-viral-ai-live-stream-080041056.html) - *"OK, this viral AI live stream software is truly terrifying"*
 - [**CNN Brasil**](https://www.cnnbrasil.com.br/tecnologia/ia-consegue-clonar-rostos-na-webcam-entenda-funcionamento/) - *"AI can clone faces on webcam; understand how it works"*
 - [**Bloomberg Technoz**](https://www.bloombergtechnoz.com/detail-news/71032/kenalan-dengan-teknologi-deep-live-cam-bisa-jadi-alat-menipu) - *"Get to know Deep Live Cam technology, it can be used as a tool for deception."*
 - [**TrendMicro**](https://www.trendmicro.com/vinfo/gb/security/news/cyber-attacks/ai-vs-ai-deepfakes-and-ekyc) - *"AI vs AI: DeepFakes and eKYC"*
 - [**PetaPixel**](https://petapixel.com/2024/08/14/deep-live-cam-deepfake-ai-tool-lets-you-become-anyone-in-a-video-call-with-single-photo-mark-zuckerberg-jd-vance-elon-musk/) - *"Deepfake AI Tool Lets You Become Anyone in a Video Call With Single Photo"*
 - [**SomeOrdinaryGamers**](https://www.youtube.com/watch?time_continue=1074&v=py4Tc-Y8BcY) - *"That's Crazy, Oh God. That's Fucking Freaky Dude... That's So Wild Dude"*
 - [**IShowSpeed**](https://www.youtube.com/live/mFsCe7AIxq8?feature=shared&t=2686) - *"Alright look look look, now look chat, we can do any face we want to look like chat"*
 - [**TechLinked (Linus Tech Tips)**](https://www.youtube.com/watch?v=wnCghLjqv3s&t=551s) - *"They do a pretty good job matching poses, expression and even the lighting"*
 - [**IShowSpeed**](https://youtu.be/JbUPRmXRUtE?t=3964) - *"What the F***! Why do I look like Vinny Jr? I look exactly like Vinny Jr!? No, this shit is crazy! Bro This is F*** Crazy!"*


## Credits

-   [ffmpeg](https://ffmpeg.org/): for making video-related operations easy
-   [Henry](https://github.com/henryruhs): One of the major contributor in this repo
-   [deepinsight](https://github.com/deepinsight): for their [insightface](https://github.com/deepinsight/insightface) project which provided a well-made library and models. Please be reminded that the [use of the model is for non-commercial research purposes only](https://github.com/deepinsight/insightface?tab=readme-ov-file#license).
-   [havok2-htwo](https://github.com/havok2-htwo): for sharing the code for webcam
-   [GosuDRM](https://github.com/GosuDRM): for the open version of roop
-   [pereiraroland26](https://github.com/pereiraroland26): Multiple faces support
-   [vic4key](https://github.com/vic4key): For supporting/contributing to this project
-   [kier007](https://github.com/kier007): for improving the user experience
-   [qitianai](https://github.com/qitianai): for multi-lingual support
-   [laurigates](https://github.com/laurigates): Decoupling stuffs to make everything faster!
-   [maxwbuckley](https://github.com/maxwbuckley): For making the effort to optimize this for mac!
-   and [all developers](https://github.com/hacksider/Deep-Live-Cam/graphs/contributors) behind libraries used in this project.
-   Footnote: Please be informed that the base author of the code is [s0md3v](https://github.com/s0md3v/roop)
-   All the wonderful users who helped make this project go viral by starring the repo ❤️

[![Stargazers](https://reporoster.com/stars/hacksider/Deep-Live-Cam)](https://github.com/hacksider/Deep-Live-Cam/stargazers)

## Contributions

![Alt](https://repobeats.axiom.co/api/embed/fec8e29c45dfdb9c5916f3a7830e1249308d20e1.svg "Repobeats analytics image")

## Stars to the Moon 🚀

<a href="https://star-history.com/#hacksider/deep-live-cam&Date">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=hacksider/deep-live-cam&type=Date&theme=dark" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=hacksider/deep-live-cam&type=Date" />
   <img alt="Star History Chart" src="https://api.star-history.com/svg?repos=hacksider/deep-live-cam&type=Date" />
 </picture>
</a>
