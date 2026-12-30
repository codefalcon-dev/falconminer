<div align="center">

<img src="static/codefalcon.png" width="72" alt="CodeFalcon">

# FalconMiner

**CODEFALCON SIGNATURE** &nbsp; · &nbsp; NVIDIA CUDA &nbsp; / &nbsp; FJAR &nbsp; / &nbsp; BC3

[![Version](https://img.shields.io/badge/version-v0.1.17-51f5ff?style=flat-square)](https://github.com/codefalcon-dev/falconminer/releases/tag/v0.1.17)
[![License: MIT](https://img.shields.io/badge/license-MIT-49edce?style=flat-square)](LICENSE)
![CUDA](https://img.shields.io/badge/NVIDIA-CUDA-76b900?style=flat-square)
![Platform](https://img.shields.io/badge/Windows%20%7C%20Linux-x86__64-a4c8df?style=flat-square)
![Protocol](https://img.shields.io/badge/Stratum-V1-55efbd?style=flat-square)

[**Download**](#download) · [Linux CLI](#linux-cli) · [Windows](#windows) · [FalconLink](#falconlink) · [Build](#build-from-source) · [CodeFalcon Pool](https://pool.codefalcon.dev/)

</div>

Mine **FJAR with SHA3-256T** or **BC3 with BC3Hash** on one or more NVIDIA cards. Pick a pool and GPUs in the desktop app, or run the same CUDA engine from a Linux terminal. No browser, local web server or CPU mining.

![FalconMiner desktop showing GPU selection, wallet controls, share statistics and the rolling hashrate graph](docs/desktop.png)

*Desktop preview with simulated activity. The rates are examples, not benchmarks.*

## Download

| Platform | FalconMiner v0.1.17 | Start here |
|:--|:--|:--|
| Windows x64 | [**FalconMiner-v0.1.17.exe**](https://github.com/codefalcon-dev/falconminer/releases/download/v0.1.17/FalconMiner-v0.1.17.exe) | Double-click for the desktop app |
| Linux x86-64 | [**FalconMiner-v0.1.17-linux-x86_64.tar.gz**](https://github.com/codefalcon-dev/falconminer/releases/download/v0.1.17/FalconMiner-v0.1.17-linux-x86_64.tar.gz) | CLI by default, optional `--gui` |
| Source | [Source ZIP](https://github.com/codefalcon-dev/falconminer/releases/download/v0.1.17/FalconMiner-v0.1.17-source.zip) | [Build instructions](#build-from-source) |

[SHA-256 checksums](https://github.com/codefalcon-dev/falconminer/releases/download/v0.1.17/FalconMiner-v0.1.17-SHA256SUMS) · [All releases](https://github.com/codefalcon-dev/falconminer/releases)

**Hardware:** NVIDIA Turing or newer (compute capability 7.5+), with a compatible NVIDIA driver. The Windows build uses CUDA 13.2 and the Linux build uses CUDA 12.9. You do not need the CUDA Toolkit to run a prebuilt package. Linux needs glibc 2.34+ and Python 3.10+. Windows includes Python.

> **BC3 pool status:** BC3Hash passes the reference vectors, but the CodeFalcon BC3 endpoint has closed some connections after submission without acknowledging the share. Check for **Accepted** messages. **Authorized** alone does not mean the pool credited work.

## Linux CLI

### 1. Check the machine and install prerequisites

On Ubuntu 22.04+ or Debian 12+, paste this into **Bash**. On a rented GPU instance, use an NVIDIA image with a working driver. If `nvidia-smi` cannot see your cards, fix the host driver or GPU passthrough first.

```sh
(
  set -e
  nvidia-smi -L
  if [ "$(id -u)" -eq 0 ]; then
    apt-get update
    apt-get install -y ca-certificates curl tar gzip coreutils python3
  else
    sudo apt-get update
    sudo apt-get install -y ca-certificates curl tar gzip coreutils python3
  fi
  python3 -c 'import sys; assert sys.version_info >= (3, 10), "Python 3.10+ required"'
)
```

### 2. Download, verify and test

This installs under `$HOME/FalconMiner-v0.1.17`. The self-test checks **both algorithms on every visible GPU** without using a wallet or opening a pool connection. The commands stop if verification fails.

```sh
(
  set -eu
  cd "$HOME"
  name=FalconMiner-v0.1.17
  base=https://github.com/codefalcon-dev/falconminer/releases/download/v0.1.17
  file="$name-linux-x86_64.tar.gz"
  curl -fSL --retry 3 "$base/$file" -o "$file"
  curl -fSL --retry 3 "$base/$name-SHA256SUMS" -o "$name-SHA256SUMS"
  awk -v file="$file" '$2 == file {print $1 "  " $2}' "$name-SHA256SUMS" | sha256sum -c -
  tar -xzf "$file"
  cd "$name"
  "./$name" --list-devices
  "./$name" --self-test
)
```

### 3. Start mining

Choose **one** command block. It prompts for your **public payout address** and adds a worker name. Change `rig01` if another rig uses the same address. Stop with **Ctrl+C**. Never enter a private key or seed phrase.

**FJAR · SHA3-256T · all GPUs**

```sh
(
  read -r -p "FJAR public address: " wallet
  test -n "$wallet" && "$HOME/FalconMiner-v0.1.17/FalconMiner-v0.1.17" -a sha3-256t -u "$wallet.rig01" --devices all
)
```

**BC3 · BC3Hash · GPU 0**

```sh
(
  read -r -p "BC3 public address: " wallet
  test -n "$wallet" && "$HOME/FalconMiner-v0.1.17/FalconMiner-v0.1.17" -a bc3hash -u "$wallet.rig01" --devices 0
)
```

**Custom Stratum V1 · choose your algorithm and GPUs**

```sh
(
  read -r -p "Algorithm (sha3-256t or bc3hash): " algo
  read -r -p "Stratum URL including port: " pool
  read -r -p "Wallet.worker or pool username: " worker
  read -r -p "CUDA devices (all, 0, or 0,1): " cards
  test -n "$pool" && test -n "$worker" &&
    "$HOME/FalconMiner-v0.1.17/FalconMiner-v0.1.17" -a "$algo" -o "$pool" -u "$worker" --devices "$cards"
)
```

| Option | Meaning |
|:--|:--|
| `--devices all` | All visible NVIDIA GPUs (CLI default) |
| `--devices 1` | Only CUDA device 1 |
| `--devices 0,2` | CUDA devices 0 and 2, sharing one pool session |
| `--list-devices` | Print CUDA indices and exit. Indices may differ from `nvidia-smi`. |
| `-o` | Override the endpoint with `stratum+tcp://host:port`, `stratum+ssl://host:port` or `stratum+tls://host:port` |
| `-p` | Pool password, default `x`. Prefer `FALCON_PASSWORD` for sensitive values; command-line arguments can be visible to other users. |
| `--gui` / `--headless` | Desktop / CLI. Linux CLI requires `-u`. |
| `--version` | Print the same versioned name sent in `mining.subscribe` |

<details>
<summary><strong>Optional Linux desktop</strong></summary>

Use a graphical Linux session with a display. Tk is required; Pillow adds the header artwork.

```sh
sudo apt-get install -y python3-tk python3-pil python3-pil.imagetk
"$HOME/FalconMiner-v0.1.17/FalconMiner-v0.1.17" --gui
```

</details>

## BC3 CUDA kernel

Version 0.1.17 runs BC3 as a sequence of CUDA kernels. Initialization
and the power stage use one thread per candidate. Point normalization and
the final transform group eight candidates per thread. The pipeline uses
256 threads per block and up to 148.75 MiB of scratch per scan. It reuses
this space in chunks for larger inputs and reduces the chunk size under
allocation pressure. FJAR keeps its separate 128-thread launch.

At first BC3 use, sm_120 cards select a point table by free GPU memory:

| Free at setup | Point table | Approximate table size |
|---|---|---|
| At least 24 GiB | 22-bit | 12 GiB |
| At least 6 GiB | 20-bit | 3.25 GiB |
| Less than 6 GiB or earlier architectures | 16-bit | 256 MiB |

If a larger table cannot be allocated, the miner tries the next size.
Allow about 32 MiB more for fixed powers, plus CUDA runtime and scan
memory. Setup runs in chunks and may take several seconds.
FJAR alone does not allocate the BC3 point table.
These are forward computation changes only. Header format, proof bytes, pool
targets and the FJAR path are unchanged. The test suite checks complete batches
against pre-change proofs, including the final 64 nonces in the 32-bit range.

## Automatic GPU tuning

Both BC3Hash and SHA3-256T (including FalconLink for either coin) tune automatically in the
desktop app and CLI. No configuration or wallet change is needed. Each GPU tests
batch sizes independently while submitting real work. The miner skips warm-up,
times at least five full scans per size and uses median scan time. It favors
shorter batches within 2% and uses a 500 ms latency threshold to limit stale work.
This is a selection threshold, not a hard timeout. Pool difficulty and the
remaining nonce range can shorten scans. A sustained 15% slowdown for 30 seconds
triggers a new search. Starting a new session also tunes again.

For desktop RTX 5090 cards, BC3 starts at 348,160 candidates and checks 304,640
and 261,120 instead of ramping from 2,048 through 278,528. This profile is based on
prior 400 W measurements, not a fixed batch or a power setting. It steps down
further if all three exceed the latency threshold and respects pool limits.
On other BC3 GPUs with a known SM count up to 170, tuning starts with one
grouped block per SM (256 threads × 8 candidates × SM count). It tries whole
multiples up to 348,160 candidates, stepping down if the first scan median
exceeds 500 ms or the pool caps the batch. Unknown devices retain the small
starting batch. FJAR retains its own sweep. The offline
benchmark uses the same profiles as live mining.

Look for **GPU … auto** and **selected** in session activity. Share replies
show cumulative accepted/rejected counts for the submitting GPU and actual batch
size. Compare equal-duration runs at the same pool difficulty, not raw counts
from unequal tuning windows. The miner optimizes local speed, not pool luck.

Offline test on Linux (no shares submitted, no settings saved):

```sh
./FalconMiner-v0.1.17 --benchmark -a bc3hash --devices 0
./FalconMiner-v0.1.17 --benchmark -a sha3-256t --devices 0
```

On Windows use `.\FalconMiner-v0.1.17.exe --benchmark -a bc3hash --devices 0 | Out-Host`
in PowerShell. Stop other workloads on the test GPU for comparable measurements.
Both releases include native sm_75, sm_86, sm_89 and sm_120 (Blackwell) code
and retain compute_75 PTX. The hash algorithms are unchanged.

## Windows

1. Download and open **FalconMiner-v0.1.17.exe**. The desktop starts idle.
2. Click **FJAR** (SHA3-256T) or **BC3** (BC3Hash). The selected coin is highlighted. Choose **CodeFalcon Pool**, **FalconLink-Gateway** (BC3 or FJAR) or **Custom Stratum**.
3. Enter your public address followed by a worker name, for example `ADDRESS.rig01`. Choose one or more graphics cards.
4. Select **Start mining**. Watch for accepted shares. **Stop mining** unlocks settings; closing the window stops mining.

### Saved profiles

The desktop remembers the last algorithm, connection, custom and gateway URLs, selected GPUs and address history **separately for each algorithm**. Use **Save** or Enter to add another address. The dropdown recalls a saved address; **Forget** removes the selected entry. Settings also save on Start, algorithm changes and exit. Saved addresses never start mining automatically. The CLI does not read or overwrite desktop profiles.

The desktop stores public addresses and GPU selections locally in `settings.json`, not in the application folder. The pool password field displays its value in plain text (for example, `d=0.01`). Hide it before sharing screenshots. Pool passwords are not saved. Delete this file with the app closed to reset profiles without erasing block history.

| OS | Local data folder |
|:--|:--|
| Windows | `%LOCALAPPDATA%\FalconMiner` |
| Linux | `$XDG_STATE_HOME/FalconMiner` or `~/.local/state/FalconMiner` |

## Pool connections

| Algorithm | Network | Default direct endpoint |
|:--|:--|:--|
| SHA3-256T | [FJAR](https://pool.codefalcon.dev/?coin=fjar) | `stratum+tcp://stratum.codefalcon.dev:8758` |
| BC3Hash | [BC3](https://pool.codefalcon.dev/?coin=bc3) | `stratum+tcp://stratum.codefalcon.dev:8757` |

Direct mining needs no gateway. Custom pools must support the selected algorithm and compatible Stratum V1 jobs. Plain TCP does not protect credentials. Use a TLS endpoint when available. Stratum V2 and solo node RPC are not supported.

## FalconLink

For **BC3 or FJAR**, run [FalconLink-Gateway v0.16.0 or newer](https://github.com/codefalcon-dev/falconlink-gateway#gpu-miner-integration--bitcoiniii-and-fjarcode) with a synced node for the same coin. BC3 requires the BitcoinIII verification library on the gateway, not on the miner. Set the payout address and TIDES or Surge **on the gateway**. Connect FalconMiner to its **miner port**, not its encrypted upstream port. Use the same payout address as the gateway.

```sh
(
  read -r -p "Gateway host [127.0.0.1]: " host
  read -r -p "Gateway miner port [3333]: " port
  read -r -p "BC3 gateway payout address: " wallet
  test -n "$wallet" && "$HOME/FalconMiner-v0.1.17/FalconMiner-v0.1.17" -a bc3hash --falconlink \
    -o "stratum+tcp://${host:-127.0.0.1}:${port:-3333}" -u "$wallet.rig01" --devices all
)
```

For **FJAR**, replace `-a bc3hash` with `-a sha3-256t` (the default). Omit `-o` for a local gateway on port 3333. For BC3, do not connect the miner to 28919 or 28929: these are the gateway's encrypted TIDES and Surge uplinks. Use `-p x` for VarDiff or e.g. `-p d=0.01` for fixed difficulty. Each coin remembers its own gateway URL in the desktop app.

**Gateway acknowledgements** include local-only shares. The estimated rate measures work accepted by the gateway, not pool credit. Check the gateway and pool dashboards for upstream results.

## Reading the dashboard

- **Hashrate:** rolling 60-second average, using the available interval while warming up. The graph covers two minutes.
- **Accepted / rejected:** acknowledged submissions for this session. A connection closing without an answer is neither.
- **Accepted work (session est.):** CLI and desktop show estimated H/s from pool or gateway acknowledgements across all selected GPUs. Each accepted share contributes `2^256 / (assigned pool target + 1)` expected hashes, using the target of its original job even after a difficulty change. Divide the total by elapsed session seconds including reconnects. The estimate freezes on stop and resets on the next start. It is not the local 60-second rate, a payout estimate, or a fixed-window pool statistic. Short sessions can vary widely.
- **Recent accepted work:** the second estimate uses acknowledgements in the last 120 seconds, including downtime. During warm-up it shows the actual shorter interval. The count is for that window only; the session count is separate. The CLI also shows the combined 60-second local rate for all selected GPUs as `rig (60s)`. Compare the same windows across machines and do not add successive readings.
- **FJAR / Blocks and BC3 / Blocks:** separate lifetime counts for the selected coin. Proofs from versions before v0.1.15 have no coin identifier and remain unassigned; their count appears in the startup log. New counts include unique proofs meeting the job's network target that received a positive pool acknowledgement. The local `blocks.sqlite3` counter survives upgrades. It is not a chain confirmation or payout guarantee.

### Optional BC3 launch probe (source only)

On a Linux development host, compile for the test GPU (e.g. `sm_120` for RTX 5090,
`sm_89` for RTX 4060 or `sm_86` for RTX 3080):

```sh
nvcc -std=c++17 -O3 --maxrregcount=128 -arch=sm_120 -Xptxas=-v probe.cu -o probe
CUDA_VISIBLE_DEVICES=0 ./probe > blocks.csv
```

Exclude warm-up round -1. Compare median kernel times for five launches per
block size, each with 348,160 candidates. Timing covers the full pipeline. Grid, register,
local memory and theoretical occupancy figures refer only to the point stage. Local storage is not a spill count. Where hardware
counters are available, profile the first point stage of the second scan (256 threads) with
`ncu --section Occupancy --section WarpStateStats --section MemoryWorkloadAnalysis --section SchedulerStats --kernel-name regex:point_phase --launch-skip 16 --launch-count 1 ./probe`.

## Troubleshooting

| Symptom | Check |
|:--|:--|
| No CUDA devices | Run `nvidia-smi -L` and `--list-devices`. Check the driver and container GPU access. |
| Saved GPU unavailable | Select a visible card and save the profile. The desktop follows physical GPUs by CUDA UUID when available. |
| Authorization refused | Verify the algorithm, payout address, worker syntax and pool password. |
| Pool closed after submit | Compare the pool log with the timestamp and worker. FalconMiner retries with increasing delays. |
| Missing Tk or no display | Use CLI mode on servers. Tk is only required for `--gui`. |
| Library or glibc error | Extract the entire archive, not just the launcher. Build from source on older distributions. |

## Build from source

<details>
<summary><strong>Linux · CUDA Toolkit 12.8+ and a compatible C++ compiler</strong></summary>

Install the [NVIDIA CUDA Toolkit](https://developer.nvidia.com/cuda-downloads) for your distribution before building. A working driver alone does not provide `nvcc`.

```sh
(
  set -e
  nvcc --version
  git clone --branch v0.1.17 --depth 1 https://github.com/codefalcon-dev/falconminer.git
  cd falconminer
  sh build.sh
  python3 falcon.py --self-test
  python3 -m unittest -v
)
```

</details>

<details>
<summary><strong>Windows · Visual Studio 2022 C++ tools, CUDA Toolkit 13.2 and Python 3.10+</strong></summary>

```powershell
git clone --branch v0.1.17 --depth 1 https://github.com/codefalcon-dev/falconminer.git
Set-Location falconminer
python -m pip install pillow "pyinstaller>=6,<7"
.\build.cmd
python falcon.py --self-test
python -m unittest -v
```

</details>

Builds go to `dist/`. Tests use real CUDA devices and a loopback pool. The desktop tests skip when Tk or a display is unavailable. To export just the reviewed source files, run `python source_release.py`.

## License

FalconMiner is released under the [MIT License](LICENSE). Copyright © 2026 CodeFalcon.

## Credits

- [CodeFalcon v12.0](https://github.com/codefalcon-dev/sha3-256t-miner/releases/tag/v12.0) — original CUDA SHA3 permutation.
- [BC3Hash](https://bc3.network/#bc3hash) — protocol specification, constants and reference implementation.
- [FalconLink-Gateway](https://github.com/codefalcon-dev/falconlink-gateway) — CodeFalcon artwork and logo, included under the [asset license](static/LICENSE).
