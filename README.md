<a id="readme-top"></a>

<div align="center">

# LLM Deployment Workshop

**Qwen + vLLM + Open WebUI**

**English** | [简体中文](README_CN.md)

[What you will build](#build) · [Steps at a glance](#steps) · [Before you start](#prerequisites) · [Model and hardware](#model) · [Troubleshooting](#step-13) · [References](#refs)

</div>

A hands-on tutorial (60–90 minutes) for deploying an open-weight Qwen model on one RONIN or AWS GPU server, serving it with vLLM through an OpenAI-compatible API, calling it from Python, and sharing it with other researchers through Open WebUI.

Every command is shown. You run each one yourself; nothing is hidden in an installation script.

<a id="build"></a>

## What you will build

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
flowchart TB
    ra["<b>Researcher A</b><br/>browser / Python"]
    rb["<b>Researcher B</b><br/>browser / Python"]
    rc["<b>Researcher C</b><br/>browser / Python"]
    tunnel(["one SSH tunnel per researcher"])

    subgraph server["One GPU server"]
        direction TB
        webui["<b>Open WebUI</b><br/>127.0.0.1:8080<br/>accounts and chat history"]
        vllm["<b>vLLM</b><br/>127.0.0.1:8000<br/>the only inference engine"]
        weights[("<b>Qwen weights</b><br/>~/models/Qwen3-8B<br/>on the persistent disk")]
        webui -- "OpenAI-compatible API + API key" --> vllm
        vllm -. "loads the weights once into GPU memory" .-> weights
    end

    ra & rb & rc --- tunnel
    tunnel --> server

    classDef local fill:#dbeafe,stroke:#2563eb,color:#0f172a
    classDef remote fill:#dcfce7,stroke:#16a34a,color:#0f172a
    classDef disk fill:#fef3c7,stroke:#d97706,color:#0f172a
    classDef link fill:#f1f5f9,stroke:#64748b,color:#0f172a
    class ra,rb,rc local
    class webui,vllm remote
    class weights disk
    class tunnel link
    style server fill:none,stroke:#16a34a,stroke-width:2px,stroke-dasharray:6 4
```

The model is loaded once and shared by everyone. Both services listen only on the server's loopback address (`127.0.0.1`), so they are reachable only from the server itself and through SSH.

<a id="steps"></a>

## Steps at a glance

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300, "minNodeWidth": 0, "rankSpacing": 36}}}%%
flowchart LR
    p1("<b>Prepare<br/>the server</b><br/>Steps 1–3")
    p2("<b>Deploy<br/>the model</b><br/>Steps 4–5")
    p3("<b>Call<br/>the API</b><br/>Steps 6–8")
    p4("<b>Share with<br/>researchers</b><br/>Steps 9–11")
    p5("<b>Operate and<br/>troubleshoot</b><br/>Steps 12–13")
    p1 --> p2 --> p3 --> p4 --> p5
    spacer[" <br/> <br/> "]
    classDef phase fill:#f1f5f9,stroke:#64748b,color:#0f172a
    class p1,p2,p3,p4,p5 phase
    style spacer fill:none,stroke:none
```

| Phase | Step | Who |
|---|---|---|
| **Prepare the server** | [1 · Create and connect to the GPU server](#step-1) | Admin |
|  | [2 · Verify the environment](#step-2) | Admin |
|  | [3 · Install uv and configure the Python environment](#step-3) | Admin |
| **Deploy the model** | [4 · Download the model weights from Hugging Face](#step-4) | Admin |
|  | [5 · Serve the model with vLLM](#step-5) | Admin |
| **Call the API** | [6 · Test the API with curl](#step-6) | Admin |
|  | [7 · Run inference from Python](#step-7) | Admin |
|  | [8 · Access a model deployed by another researcher](#step-8) | Researcher |
| **Share with researchers** | [9 · Serve multiple concurrent researchers](#step-9) | Admin |
|  | [10 · Install and configure Open WebUI](#step-10) | Admin |
|  | [11 · Share Open WebUI with other researchers](#step-11) | Admin and researchers |
| **Operate and troubleshoot** | [12 · Manage and stop the deployment](#step-12) | Admin |
|  | [13 · Troubleshooting](#step-13) | Everyone |

<a id="prerequisites"></a>

## Before you start

You need:

- A RONIN project or an AWS account that is allowed to start a GPU machine. The machine costs money while it runs (see Step 12).
- A local computer with a terminal, `ssh`, `git`, `curl` and a web browser. Local commands are written for macOS and Linux. On Windows, run them inside WSL (Ubuntu).
- Basic Python. No Linux, cloud or GPU experience is assumed.

> [!IMPORTANT]
> Use only public or synthetic example data in this workshop. Do not enter patient records or sensitive research data.

### Where to run each command

Every command block has one of these labels:

| Label | Meaning |
|---|---|
| 🟦 **Local computer** | A terminal on your own laptop or desktop. |
| 🟩 **Remote GPU server** | Your SSH session on the GPU server. |
| 🟢 **Additional remote terminal** | A tmux session on the server, in which vLLM or Open WebUI runs. |
| 🔵 **Additional local terminal** | Another terminal window on your own computer, for an SSH tunnel that must stay open. |

Blue marks your own computer and green marks the server. A square is your first terminal there, and a circle is an additional one.

Two roles appear in the text. The **admin** deploys the model (Steps 1–7 and 9–12). A **researcher** only uses a model that an admin deployed (Step 8 and Step 11).

### Names used in this tutorial

| Item | Value |
|---|---|
| SSH alias of the server | `llm-gpu` |
| Repository on the server | `~/llm_deployment_workshop` |
| vLLM Python environment | `~/llm_deployment_workshop/.venv` |
| Model directory | `~/models/Qwen3-8B` |
| Served model name | `qwen3-8b` |
| vLLM API | `http://127.0.0.1:8000/v1` |
| API key | file `~/.vllm_api_key`, variable `VLLM_API_KEY` |
| Open WebUI directory | `~/open-webui` (environment in `.venv`, data in `data`) |
| Open WebUI address | `http://127.0.0.1:8080` |
| tmux sessions | `vllm`, `webui` |

### Software versions

| Component | Version |
|---|---|
| Python (both environments) | 3.12 |
| uv | 0.13.13 |
| vLLM | 0.34.0 (installs PyTorch 2.14.0, CUDA 13.0 build) |
| huggingface_hub (`hf` command) | 2.6.0 |
| OpenAI Python SDK | 3.66.0 |
| Open WebUI | 0.13.5 |
| NVIDIA driver on the server | 580 or newer |
| Model | `Qwen/Qwen3-8B`, revision `b968826d9c46dd6066d109eabc6255188de91218` |

<a id="model"></a>

## Model and hardware

**Primary model: [`Qwen/Qwen3-8B`](https://huggingface.co/Qwen/Qwen3-8B).** A chat model with 8.2 billion parameters, published in BF16 precision under Apache-2.0. It is not gated, so no Hugging Face account is needed. It is listed in vLLM's supported models.

GPU memory is used by three things:

| Part | Qwen3-8B | Why |
|---|---|---|
| Weights | 16.4 GB on disk, about 15.3 GiB in GPU memory | BF16 stores each parameter in 2 bytes: 8.2 billion × 2 bytes. |
| KV cache | about 0.14 MiB per token, so about 1.1 GiB for one full 8,192-token request | vLLM keeps intermediate results for every token of every request that is being processed. Longer contexts and more simultaneous requests need more. |
| Runtime overhead | roughly 1–2 GiB (estimate) | CUDA libraries and working memory. |

A single GPU sold as "24 GB" is therefore enough for Qwen3-8B: about 15.3 GiB of weights plus a few GiB of KV cache shared by all running requests. A 16 GB GPU is too small for the BF16 weights.

Recommended machines (AWS instance types; RONIN offers the same types as "machine types"):

| Model | GPU needed | Examples | Disk |
|---|---|---|---|
| `Qwen/Qwen3-8B` (BF16, this tutorial) | 1 GPU with 24 GB, 32 GiB RAM | `g5.2xlarge` (1× A10G), `g6.2xlarge` (1× L4) | 150 GB |
| `Qwen/Qwen3-32B` (BF16) | 80 GB or more in total | `p5.4xlarge` (1× H100 80 GB), `g7e.2xlarge` (1× 96 GB), `g6e.12xlarge` (4× L40S 48 GB) | 300 GB |
| `Qwen/Qwen3-32B-AWQ` (4-bit quantized) | 1 GPU with 48 GB | `g6e.2xlarge` (1× L40S) | 150 GB |

<a id="larger-model"></a>

### Using a 30B–32B model instead

The procedure stays the same. Only these things change:

<details>
<summary><b>Show the four changes and the notes on larger models</b></summary>

1. **Machine (Step 1).** [`Qwen/Qwen3-32B`](https://huggingface.co/Qwen/Qwen3-32B) has 32.8 billion parameters: 65.5 GB on disk, about 61 GiB in GPU memory, and about 0.25 MiB of KV cache per token. Choose a machine from the table above.
2. **Download (Step 4).** Use this command instead:

   🟩 Run on: **Remote GPU server**

   ```bash
   hf download Qwen/Qwen3-32B --revision 9216db5781bf21249d130ec9da846c4624c16137 --local-dir ~/models/Qwen3-32B
   ```

3. **Serve (Step 5).** Change the model path and the served name. On a machine with 4 GPUs, set `--tensor-parallel-size 4` so that the model is split across them; on a single large GPU, keep `1`.

   🟢 Run on: **Additional remote terminal** (tmux session `vllm`)

   ```bash
   vllm serve ~/models/Qwen3-32B \
     --served-model-name qwen3-32b \
     --host 127.0.0.1 \
     --port 8000 \
     --dtype bfloat16 \
     --max-model-len 8192 \
     --gpu-memory-utilization 0.90 \
     --tensor-parallel-size 4 \
     --default-chat-template-kwargs '{"enable_thinking": false}' \
     --enable-auto-tool-choice \
     --tool-call-parser hermes
   ```

4. **Clients (Steps 6–11).** Send `qwen3-32b` instead of `qwen3-8b` as the model name. For the Python example, run `export VLLM_MODEL="qwen3-32b"` first.

Two notes on choosing a larger model:

- **Total versus active parameters.** [`Qwen/Qwen3-30B-A3B`](https://huggingface.co/Qwen/Qwen3-30B-A3B) is a mixture-of-experts model: 30.5 billion parameters in total, of which about 3.3 billion are active for each token. GPU memory follows the total (61.1 GB of weights must be loaded), so it needs the same class of machine as Qwen3-32B. Speed follows the active parameters, so it generates faster.
- **Multiple GPUs or quantization.** Use several GPUs with `--tensor-parallel-size` when the weights do not fit on one GPU. Use a quantized model such as [`Qwen/Qwen3-32B-AWQ`](https://huggingface.co/Qwen/Qwen3-32B-AWQ) (19.3 GB, revision `0499c3ac83fdef8810b907a23894ba91e95eddd8`) when you only have one mid-size GPU; it trades some accuracy for memory. For this model, remove `--dtype bfloat16` from the serve command.

</details>

The larger-model variants are derived from documentation and model metadata. They were not run for this tutorial.

---

<a id="step-1"></a>

## Step 1: Create and connect to the GPU server

> 🎯 **Goal:** a running GPU server and a working SSH connection from your computer.

### 1.1 Create the server

Whatever platform you use, the server needs:

- Ubuntu 22.04 or 24.04 (x86_64) with the **NVIDIA driver already installed**, version 580 or newer.
- One GPU with 24 GB memory and 32 GiB RAM, for example `g5.2xlarge` or `g6.2xlarge`.
- A disk of at least 150 GB.
- An SSH key, and SSH access (port 22) restricted to you or your institution's network. No other inbound port is needed.

**Option A: RONIN (institution-specific).** Your institution decides who may create GPU machines, which machine types and budgets are available, and from which networks you may connect. Ask your RONIN administrator if anything below is missing.

1. Log in to your institution's RONIN and open your project.
2. Open **New AI Machine**. This menu item exists only if AI Machine tools are enabled for your project.
3. Base image: the images are based on the AWS Deep Learning AMIs and include the NVIDIA drivers. Choose one without a framework if it is offered; PyTorch and TensorFlow are not needed. If you choose a framework image, RONIN activates that image's Python environment when you log in. This does no harm: the `source .venv/bin/activate` commands in this tutorial switch to the right environment.
4. Add an LLM: select nothing. This workshop serves the model with vLLM.
5. Address: choose a machine name. The full address is `<machine-name>.<your RONIN domain>`.
6. Machine type: `g5.2xlarge` or `g6.2xlarge`.
7. Storage: keep the root drive at 150 GB (the default) or larger.
8. SSH key: create a new key or select an existing one. A new key is downloaded as a `.pem` file.
9. Review and launch. Wait 5–10 minutes after the machine shows as running before you connect for the first time.

**Option B: AWS EC2.** In the EC2 console choose **Launch instance** and set:

1. AMI: search for `Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 24.04)`.
2. Instance type: `g5.2xlarge` or `g6.2xlarge`. Your account needs a vCPU quota of at least 8 for "Running On-Demand G and VT instances".
3. Key pair: create a new key pair and download the `.pem` file.
4. Network settings: allow SSH only from **My IP**.
5. Storage: 150 GiB.
6. Launch the instance and wait until its status checks pass.

### 1.2 Collect the connection details

You need three values:

| Value | RONIN | AWS EC2 |
|---|---|---|
| Server address | `<machine-name>.<your RONIN domain>` | "Public IPv4 DNS" of the instance |
| User name | `ubuntu` | `ubuntu` |
| Private key file | the `.pem` file you downloaded | the `.pem` file you downloaded |

### 1.3 Connect with SSH

Move the key file into `~/.ssh`. Replace `my-key.pem` with the name of your file.

🟦 Run on: **Local computer**

```bash
mkdir -p ~/.ssh
chmod 700 ~/.ssh
mv ~/Downloads/my-key.pem ~/.ssh/my-key.pem
```

Store the three values in variables. Replace the address and the key path with your own.

🟦 Run on: **Local computer**

```bash
SERVER_ADDRESS="my-machine.example.edu"
SERVER_USER="ubuntu"
KEY_PATH="$HOME/.ssh/my-key.pem"
```

Protect the key and test the connection. The general format is `ssh -i <private key file> <user>@<server address>`.

🟦 Run on: **Local computer**

```bash
chmod 600 "$KEY_PATH"
ssh -i "$KEY_PATH" "$SERVER_USER@$SERVER_ADDRESS" hostname
```

The first time, SSH asks whether you trust the server: type `yes`.

✅ **Success:** the command prints the server's host name and returns to your local prompt.

### 1.4 Save a short alias

This lets you type `ssh llm-gpu` from now on. Run it in the same terminal, where the three variables are still set.

🟦 Run on: **Local computer**

```bash
cat >> ~/.ssh/config <<EOF

Host llm-gpu
    HostName $SERVER_ADDRESS
    User $SERVER_USER
    IdentityFile $KEY_PATH
    IdentitiesOnly yes
    ServerAliveInterval 60
    LocalForward 8000 127.0.0.1:8000
    LocalForward 8080 127.0.0.1:8080
EOF
chmod 600 ~/.ssh/config
```

The two `LocalForward` lines forward two ports to your computer: 8000 for the vLLM API (Step 5) and 8080 for Open WebUI (Step 10).

Now open the session that you will use for the next steps.

🟦 Run on: **Local computer**

```bash
ssh llm-gpu
```

✅ **Success:** the prompt changes to something like `ubuntu@...`. From now on this terminal is the **Remote GPU server**.

Creating the machine (1.1) and its address are specific to your institution or AWS account. Everything from `ssh` onward is standard Linux and works the same on RONIN and AWS.

<div align="right">

[All steps](#steps) · [Step 2 →](#step-2)

</div>

<a id="step-2"></a>

## Step 2: Verify the environment

> 🎯 **Goal:** confirm that the server can run the workshop before you install anything.

🟩 Run on: **Remote GPU server**

```bash
cat /etc/os-release
uname -m
nvidia-smi
nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv
python3 --version
df -h ~
free -h
command -v git curl tmux openssl
```

Check the output against this list:

| Item | Requirement |
|---|---|
| Operating system | Ubuntu 22.04 or 24.04; `uname -m` prints `x86_64`. |
| GPU | `nvidia-smi` shows a table with your GPU. |
| GPU memory | `memory.total` is about 22,000 MiB or more, and `memory.free` is close to it (nothing else is using the GPU). |
| Driver | `driver_version` is 580 or newer. |
| Python | Any version. Step 3 installs its own Python 3.12. |
| Disk | `df -h ~` shows at least 60 GB under `Avail`. |
| RAM | `free -h` shows about 30 Gi or more under `total`. |
| Tools | The last command prints four paths, one each for `git`, `curl`, `tmux` and `openssl`. |

> [!NOTE]
> About CUDA: the "CUDA Version" in the header of `nvidia-smi` is the newest CUDA version that the **driver supports**. It does not mean that a CUDA toolkit is installed, and you do not need to install one. PyTorch brings its own CUDA libraries; only the driver has to be new enough. vLLM 0.34.0 uses a PyTorch build for CUDA 13.0, which needs driver 580 or newer.

If something does not match:

- No GPU, or `nvidia-smi` not found: see Troubleshooting 13.1.
- Driver older than 580: see Troubleshooting 13.2.
- GPU memory already in use: `nvidia-smi` lists the process at the bottom. RONIN AI Machines preinstall Ollama, which this workshop does not use; if it is listed, stop it with `sudo systemctl stop ollama`.
- A tool is missing: run `sudo apt-get update` and then `sudo apt-get install -y git curl tmux openssl`.
- Not enough disk space: see Troubleshooting 13.5.

<div align="right">

[← Step 1](#step-1) · [All steps](#steps) · [Step 3 →](#step-3)

</div>

<a id="step-3"></a>

## Step 3: Install uv and configure the Python environment

> 🎯 **Goal:** an isolated Python 3.12 environment that contains vLLM, the Hugging Face CLI and the OpenAI SDK. uv is the only Python tool used; do not mix it with Conda or Poetry.

### 3.1 Install uv

🟩 Run on: **Remote GPU server**

```bash
curl -LsSf https://astral.sh/uv/0.13.13/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv --version
```

The first line installs uv into `~/.local/bin`. The second line makes it available in the current terminal; new terminals find it automatically.

✅ **Success:** the last line prints a version starting with `uv 0.13.13`.

### 3.2 Get the repository

🟩 Run on: **Remote GPU server**

```bash
git clone https://github.com/YimingCao1124/llm_deployment_workshop.git ~/llm_deployment_workshop
cd ~/llm_deployment_workshop
```

If you work from a copy of this repository that is hosted somewhere else, use the HTTPS clone URL of that copy.

### 3.3 Install Python 3.12 and create the environment

🟩 Run on: **Remote GPU server**

```bash
uv python install 3.12
uv venv --python 3.12 --seed --managed-python
source .venv/bin/activate
which python
python --version
```

`uv python install` downloads a Python 3.12 that is independent of the system Python. `uv venv` creates the environment in `.venv`, and `source .venv/bin/activate` switches the current terminal to it.

✅ **Success:** `which python` prints a path ending in `llm_deployment_workshop/.venv/bin/python`, and the version is `Python 3.12.x`.

### 3.4 Install the dependencies

🟩 Run on: **Remote GPU server**

```bash
uv pip install "vllm==0.34.0" "openai==3.66.0" "huggingface_hub==2.6.0" --torch-backend=cu130
vllm download-kernels
```

This follows the installation method in the vLLM documentation: `uv pip install` with `--torch-backend`. `--torch-backend=cu130` tells uv to install the CUDA 13.0 build of PyTorch, the build that vLLM 0.34.0 is made for. The documentation uses `auto`; this tutorial sets the value explicitly so that every machine gets the same build. The download is several GB. `vllm download-kernels` fetches precompiled GPU kernels so that the first start is faster.

### 3.5 Verify

🟩 Run on: **Remote GPU server**

```bash
vllm --version
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

✅ **Success:** the first command prints `0.34.0`. The second prints `2.14.0+cu130 True`; `True` means that PyTorch can use the GPU.

> [!TIP]
> Activate this environment again in every new tmux session and after every reconnect: `cd ~/llm_deployment_workshop`, then `source .venv/bin/activate`. The steps below repeat these lines where they are needed.

<div align="right">

[← Step 2](#step-2) · [All steps](#steps) · [Step 4 →](#step-4)

</div>

<a id="step-4"></a>

## Step 4: Download the model weights from Hugging Face

> 🎯 **Goal:** a complete local copy of the model on the server's disk, downloaded explicitly before serving.

A model repository contains three kinds of files:

- **Weights** (`model-0000X-of-00005.safetensors`): the learned parameters. This is almost all of the 16.4 GB.
- **Tokenizer** (`tokenizer.json`, `vocab.json`, `merges.txt`, `tokenizer_config.json`): converts text to tokens and back, and contains the chat template.
- **Configuration** (`config.json`, `generation_config.json`): the model architecture and the default sampling settings.

The files are stored on the server's disk, in `~/models/Qwen3-8B`. Disk space and GPU memory are different things: the download only uses disk. GPU memory is used in Step 5, when vLLM loads the weights.

🟩 Run on: **Remote GPU server** (in `~/llm_deployment_workshop`, environment active)

```bash
mkdir -p ~/models
hf download Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 --local-dir ~/models/Qwen3-8B
```

`--revision` pins the exact version of the model repository, so everyone downloads identical files. No Hugging Face login or token is needed for this model; a warning about unauthenticated requests can be ignored.

Inspect the result.

🟩 Run on: **Remote GPU server**

```bash
ls -lh ~/models/Qwen3-8B
du -sh ~/models/Qwen3-8B
ls ~/models/Qwen3-8B/*.safetensors | wc -l
head -n 1 ~/models/Qwen3-8B/.cache/huggingface/download/config.json.metadata
```

✅ **Success:**

- `ls` shows five `.safetensors` files plus the tokenizer and configuration files.
- `du` reports about `16G`.
- The count is `5`.
- The last command prints the revision that was downloaded: `b968826d9c46dd6066d109eabc6255188de91218`.

To confirm that the download is complete, run the same `hf download` command again. If everything is present, it finishes quickly without downloading. If the download was interrupted, the same command continues it.

<div align="right">

[← Step 3](#step-3) · [All steps](#steps) · [Step 5 →](#step-5)

</div>

<a id="step-5"></a>

## Step 5: Serve the model with vLLM

> 🎯 **Goal:** a running OpenAI-compatible API on the server at `http://127.0.0.1:8000/v1`, protected by an API key.

### 5.1 Create an API key (once)

🟩 Run on: **Remote GPU server**

```bash
openssl rand -hex 24 > ~/.vllm_api_key
chmod 600 ~/.vllm_api_key
```

This writes a random key to a file that only your user can read.

> [!WARNING]
> Run it only once. Never put the key into this repository, a document or a chat message.

### 5.2 Start vLLM

Start vLLM inside tmux. tmux keeps a program running in the background, also after your SSH connection closes.

🟩 Run on: **Remote GPU server**

```bash
tmux new -s vllm
```

You are now inside a tmux session named `vllm`. Start vLLM in it:

🟢 Run on: **Additional remote terminal** (tmux session `vllm`)

```bash
cd ~/llm_deployment_workshop
source .venv/bin/activate
export VLLM_API_KEY="$(cat ~/.vllm_api_key)"
vllm serve ~/models/Qwen3-8B \
  --served-model-name qwen3-8b \
  --host 127.0.0.1 \
  --port 8000 \
  --dtype bfloat16 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.90 \
  --tensor-parallel-size 1 \
  --default-chat-template-kwargs '{"enable_thinking": false}' \
  --enable-auto-tool-choice \
  --tool-call-parser hermes
```

The command keeps running and prints its log. Leave the session without stopping vLLM: press <kbd>Ctrl</kbd>+<kbd>b</kbd>, release, then press <kbd>d</kbd>. This is called detaching.

| Part of the command | Meaning |
|---|---|
| `~/models/Qwen3-8B` | Model path. Because it is a local directory, vLLM downloads nothing. |
| `--served-model-name qwen3-8b` | The name that clients must send in the `model` field. |
| `--host 127.0.0.1` | Listen only on the loopback address. The API is reachable from the server itself and through SSH tunnels, not from the network. |
| `--port 8000` | The port of the API. |
| `--dtype bfloat16` | Load the weights in BF16, the precision in which the model is published. |
| `--max-model-len 8192` | Maximum context length of one request: prompt plus answer, in tokens. The model supports up to 32,768; a smaller value needs less KV cache per request. |
| `--gpu-memory-utilization 0.90` | Upper limit for the share of GPU memory that vLLM may use for weights, working memory and KV cache. 0.90 leaves 10% as a safety margin. A lower value leaves less room for the KV cache. vLLM may print a warning that part of the free memory is kept out of the KV cache; with this setting that is expected. |
| `--tensor-parallel-size 1` | Number of GPUs the model is split across. `1` means a single GPU. |
| `--default-chat-template-kwargs '{"enable_thinking": false}'` | Qwen3 can write out a reasoning phase before it answers. This switches it off by default, which gives shorter, direct answers. |
| `--enable-auto-tool-choice` | Accepts requests that include tools and lets the model decide whether to call one. Open WebUI (Step 10) attaches its built-in tools to chat requests. |
| `--tool-call-parser hermes` | How vLLM reads a tool call in the model's output. `hermes` is the parser for the format Qwen3 uses. |
| `VLLM_API_KEY` | API authentication. Clients must send this key with every request to `/v1/...`. It is passed as an environment variable so that it does not appear in the command line. |

> [!WARNING]
> The API key protects only the `/v1` paths. Other paths of the server, such as `/health`, answer without a key. This is why vLLM is bound to `127.0.0.1`. Do not expose port 8000 to a network or to the internet.

For a 30B–32B model, the model path, the served name and possibly `--tensor-parallel-size` change; see [Using a 30B–32B model instead](#larger-model). vLLM collects anonymous usage statistics by default; to switch that off, run `export VLLM_NO_USAGE_STATS=1` before `vllm serve`.

### 5.3 Watch the GPU while the model loads

🟩 Run on: **Remote GPU server**

```bash
watch -n 1 nvidia-smi
```

`Memory-Usage` grows while vLLM copies the weights from disk into GPU memory (about 15 GiB for Qwen3-8B). After that, vLLM reserves most of the remaining memory, up to the 90% limit, for the KV cache. The reserved memory stays in use while vLLM runs, even when nobody sends a request. Press <kbd>Ctrl</kbd>+<kbd>C</kbd> to leave `watch`.

### 5.4 Know when the API is ready

Loading takes a few minutes. The API is ready when the health check in Step 6.1 answers with `200`. Until then, `curl` reports that it cannot connect.

- API address on the server: `http://127.0.0.1:8000/v1`
- Model name: `qwen3-8b`

To read the vLLM log, attach to its session:

🟩 Run on: **Remote GPU server**

```bash
tmux attach -t vllm
```

Detach again with <kbd>Ctrl</kbd>+<kbd>b</kbd>, then <kbd>d</kbd>.

> [!WARNING]
> Do not press <kbd>Ctrl</kbd>+<kbd>C</kbd> here unless you want to stop vLLM.

<div align="right">

[← Step 4](#step-4) · [All steps](#steps) · [Step 6 →](#step-6)

</div>

<a id="step-6"></a>

## Step 6: Test the API with curl

> 🎯 **Goal:** confirm that the API server answers and that the model generates text.

Set the API key in this terminal. The `export` in Step 5.2 applies only inside the tmux session.

🟩 Run on: **Remote GPU server**

```bash
export VLLM_API_KEY="$(cat ~/.vllm_api_key)"
```

### 6.1 Health check

🟩 Run on: **Remote GPU server**

```bash
curl -s -o /dev/null -w "%{http_code}\n" http://127.0.0.1:8000/health
```

✅ **Success:** `200`. A result of `000` means that the server is not listening yet: wait and try again. This path needs no API key.

### 6.2 List the models

🟩 Run on: **Remote GPU server**

```bash
curl -s http://127.0.0.1:8000/v1/models \
  -H "Authorization: Bearer $VLLM_API_KEY" | python3 -m json.tool
```

✅ **Success:** a JSON object whose `data` list contains an entry with `"id": "qwen3-8b"`.

### 6.3 Chat completion

🟩 Run on: **Remote GPU server**

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $VLLM_API_KEY" \
  -d '{
    "model": "qwen3-8b",
    "messages": [{"role": "user", "content": "Explain the SIR epidemic model in simple terms."}],
    "max_tokens": 512,
    "temperature": 0.7
  }' | python3 -m json.tool
```

The response has this structure (shortened; the values will differ):

```text
{
    "id": "chatcmpl-...",
    "object": "chat.completion",
    "model": "qwen3-8b",
    "choices": [
        {
            "index": 0,
            "message": {
                "role": "assistant",
                "content": "<the answer of the model>"
            },
            "finish_reason": "stop"
        }
    ],
    "usage": {
        "prompt_tokens": <number>,
        "completion_tokens": <number>,
        "total_tokens": <number>
    }
}
```

The answer is in `choices[0].message.content`. `finish_reason` is `stop` when the model finished by itself and `length` when it reached `max_tokens`. `usage` counts the tokens of the prompt and of the answer.

**API server and model are two layers.** The API server is the HTTP program that receives requests, checks the API key, turns `messages` into a prompt and schedules the work. The model is the set of weights in GPU memory that generates the tokens. Steps 6.1 and 6.2 test only the API server; Step 6.3 tests both. Errors such as 401 (wrong key) or 404 (wrong model name) come from the API server before the model is used.

<div align="right">

[← Step 5](#step-5) · [All steps](#steps) · [Step 7 →](#step-7)

</div>

<a id="step-7"></a>

## Step 7: Run inference from Python

> 🎯 **Goal:** call the model from a Python script with the official OpenAI SDK.

The script is [`examples/inference.py`](examples/inference.py). It reads three settings from environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `VLLM_BASE_URL` | `http://127.0.0.1:8000/v1` | Address of the API, including `/v1`. |
| `VLLM_API_KEY` | none (required) | The API key. It is read from the environment so that it never appears in the code. |
| `VLLM_MODEL` | `qwen3-8b` | The served model name. |

In the request:

- `messages` is the conversation so far: a list of messages, each with a `role` (`system`, `user` or `assistant`) and a `content`.
- `temperature` controls randomness: lower values give more predictable answers, higher values more varied ones.
- `max_tokens` is the upper limit for the length of the answer, in tokens.

🟩 Run on: **Remote GPU server**

```bash
cd ~/llm_deployment_workshop
source .venv/bin/activate
export VLLM_API_KEY="$(cat ~/.vllm_api_key)"
python examples/inference.py
```

✅ **Success:** the script prints the answer of the model, followed by one line in the form `[model: qwen3-8b | prompt tokens: ... | generated tokens: ...]`.

The same script runs unchanged on a local computer that has an SSH tunnel to the server. Step 8 shows how.

<div align="right">

[← Step 6](#step-6) · [All steps](#steps) · [Step 8 →](#step-8)

</div>

<a id="step-8"></a>

## Step 8: Access a model deployed by another researcher

> 🎯 **Goal:** call the shared model from your own computer through a secure connection.

> [!NOTE]
> **This step is independent.** It is for a researcher who wants to use a model that an admin already deployed. You do **not** need a GPU, CUDA, vLLM or the model weights, and you skip Steps 1–7. All researcher commands run on your own computer.

Ask the admin for:

1. The server address and the SSH user name.
2. Authorization of your SSH key (8.1 and 8.2).
3. The API key, sent through a channel that your institution approves for secrets.
4. The served model name (`qwen3-8b` in this tutorial).

The default connection in this workshop is SSH port forwarding. If you cannot get SSH access to the server, do not ask for port 8000 to be opened. Ask the admin for an institution-approved shared endpoint instead, for example on a private network or behind authenticated HTTPS, and use its address as `VLLM_BASE_URL`. An unauthenticated vLLM API must never be exposed to the public internet.

If you are the admin, skip 8.1–8.4: your SSH connection from Step 1 already forwards port 8000. Run 8.5 and 8.6 in a terminal on your own computer.

### 8.1 Researcher: create an SSH key

🟦 Run on: **Local computer**

```bash
ssh-keygen -t ed25519 -f ~/.ssh/llm_workshop -C "llm-workshop"
cat ~/.ssh/llm_workshop.pub
```

`ssh-keygen` asks for an optional passphrase. The last command prints your **public** key as one line. Send this line to the admin. Never send the file `~/.ssh/llm_workshop`; it is your private key.

### 8.2 Admin: authorize the key for tunnelling only

Run the first line alone. Then paste the researcher's public key and press <kbd>Enter</kbd>.

🟩 Run on: **Remote GPU server**

```bash
read -r RESEARCHER_PUBKEY
```

🟩 Run on: **Remote GPU server**

```bash
echo "command=\"/bin/false\",restrict,port-forwarding,permitopen=\"127.0.0.1:8000\" $RESEARCHER_PUBKEY" >> ~/.ssh/authorized_keys
tail -n 1 ~/.ssh/authorized_keys
```

✅ **Success:** the last line of the file starts with `command=` and ends with the researcher's key.

The options in front of the key limit what it can do: no shell, no commands, and port forwarding only to `127.0.0.1:8000`, the vLLM API. This is standard OpenSSH and not specific to RONIN or AWS. Whether researchers may be given access to the machine in this way, and whether SSH (port 22) is reachable from their network, depends on your institution; confirm it with your RONIN or AWS administrator.

### 8.3 Researcher: save the connection

Replace the address with the one the admin gave you.

🟦 Run on: **Local computer**

```bash
SERVER_ADDRESS="my-machine.example.edu"
SERVER_USER="ubuntu"
cat >> ~/.ssh/config <<EOF

Host llm-gpu
    HostName $SERVER_ADDRESS
    User $SERVER_USER
    IdentityFile ~/.ssh/llm_workshop
    IdentitiesOnly yes
    ServerAliveInterval 60
EOF
chmod 600 ~/.ssh/config
```

### 8.4 Researcher: open the SSH tunnel

🔵 Run on: **Additional local terminal** (must stay open)

```bash
ssh -N -L 8000:127.0.0.1:8000 llm-gpu
```

The command prints nothing and does not return. That is correct: while it runs, port 8000 on your computer is connected to port 8000 on the server. `-N` means "run no command", and `-L 8000:127.0.0.1:8000` means "forward my local port 8000 to `127.0.0.1:8000` as seen from the server". Close the tunnel with <kbd>Ctrl</kbd>+<kbd>C</kbd> when you are done.

### 8.5 Researcher: test with curl

Run this line, then paste the API key and press <kbd>Enter</kbd>. Nothing is shown while you paste.

🟦 Run on: **Local computer**

```bash
read -s VLLM_API_KEY && export VLLM_API_KEY
```

🟦 Run on: **Local computer**

```bash
curl -s http://127.0.0.1:8000/v1/models -H "Authorization: Bearer $VLLM_API_KEY"
```

✅ **Success:** JSON text that contains the model name `qwen3-8b`.

### 8.6 Researcher: run the Python example

Stay in the terminal from 8.5, where `VLLM_API_KEY` is set. This creates a small local environment that contains only the OpenAI SDK.

🟦 Run on: **Local computer**

```bash
curl -LsSf https://astral.sh/uv/0.13.13/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
git clone https://github.com/YimingCao1124/llm_deployment_workshop.git ~/llm_deployment_workshop
cd ~/llm_deployment_workshop
uv venv --python 3.12
source .venv/bin/activate
uv pip install "openai==3.66.0"
python examples/inference.py
```

✅ **Success:** the answer of the model is printed, as in Step 7. If the admin uses a different model name, run `export VLLM_MODEL="<that name>"` first.

<div align="right">

[← Step 7](#step-7) · [All steps](#steps) · [Step 9 →](#step-9)

</div>

<a id="step-9"></a>

## Step 9: Serve multiple concurrent researchers

> 🎯 **Goal:** see that one running model serves several requests at the same time.

How this works:

- **Shared GPU.** There is one vLLM process and one copy of the weights in GPU memory. All researchers send their requests to it. Nobody loads their own model.
- **Continuous batching.** vLLM does not finish one request before it starts the next. At every generation step it processes the next token of all active requests together in one pass over the GPU, and a new request joins as soon as it arrives.
- **KV cache.** Each active request occupies KV cache in proportion to the number of tokens in its context. The cache is shared: when it is full, new requests wait until others finish.

What limits capacity:

| If you increase… | Effect |
|---|---|
| Model size | More GPU memory for weights, less left for the KV cache, slower generation per token. |
| Context length (`--max-model-len`, long chats) | More KV cache per request, so fewer requests fit at the same time. |
| Number of simultaneous requests | Higher total throughput, but each request gets slower, and requests start to wait once the KV cache is full. |

How many researchers one server can support depends on the model, the GPU and how they use it. Measure it with your own workload.

**Demonstration.** vLLM must be running (Step 5).

🟩 Run on: **Remote GPU server** (with `VLLM_API_KEY` set)

```bash
for i in 1 2 3; do
  curl -s http://127.0.0.1:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -H "Authorization: Bearer $VLLM_API_KEY" \
    -d '{"model": "qwen3-8b", "messages": [{"role": "user", "content": "Give one real-world use of the SIR epidemic model in two sentences."}], "max_tokens": 300}' \
    -o /tmp/response_$i.json &
done
wait
```

The `&` sends each request in the background, so all three are in progress at the same time. `wait` returns when all have finished. The shell prints job numbers such as `[1] 12345` while it does this; that is normal. Print the three answers:

🟩 Run on: **Remote GPU server**

```bash
for i in 1 2 3; do
  python3 -c "import json, sys; print(json.load(open(sys.argv[1]))['choices'][0]['message']['content'])" /tmp/response_$i.json
  echo "-----"
done
```

✅ **Success:** three answers.

The vLLM log shows how they were processed:

🟩 Run on: **Remote GPU server**

```bash
tmux attach -t vllm
```

The log prints a status line from time to time. It contains `Running: 3 reqs` when it catches all three requests in progress. Detach with <kbd>Ctrl</kbd>+<kbd>b</kbd>, then <kbd>d</kbd>. Then run `nvidia-smi`: `Memory-Usage` is the same as in Step 5.3, because the three requests shared the model that was already loaded.

<div align="right">

[← Step 8](#step-8) · [All steps](#steps) · [Step 10 →](#step-10)

</div>

<a id="step-10"></a>

## Step 10: Install and configure Open WebUI

> 🎯 **Goal:** a browser chat interface on the server that uses the vLLM API, with an admin account, researcher accounts and the Qwen model available to them.

Open WebUI is installed with its official Python package, in its own uv environment. A separate environment is required because Open WebUI and vLLM need different versions of the same libraries.

Prerequisite: vLLM is running (Step 5).

### 10.1 Install

🟩 Run on: **Remote GPU server**

```bash
mkdir -p ~/open-webui
cd ~/open-webui
uv venv --python 3.12 --seed --managed-python
source .venv/bin/activate
which python
uv pip install "open-webui==0.13.5" --torch-backend=cpu
```

`source .venv/bin/activate` switches this terminal from the vLLM environment to the Open WebUI environment; `which python` must now print a path ending in `open-webui/.venv/bin/python`. `--torch-backend=cpu` installs the CPU build of PyTorch: Open WebUI needs PyTorch only for small helper models, and the GPU stays reserved for vLLM.

### 10.2 Start

Open WebUI runs in its own tmux session.

🟩 Run on: **Remote GPU server**

```bash
tmux new -s webui
```

🟢 Run on: **Additional remote terminal** (tmux session `webui`)

```bash
cd ~/open-webui
source .venv/bin/activate
export DATA_DIR="$HOME/open-webui/data"
export OPENAI_API_BASE_URL="http://127.0.0.1:8000/v1"
export OPENAI_API_KEY="$(cat ~/.vllm_api_key)"
export ENABLE_OLLAMA_API=false
open-webui serve --host 127.0.0.1 --port 8080
```

The command keeps running. Detach with <kbd>Ctrl</kbd>+<kbd>b</kbd>, then <kbd>d</kbd>.

| Setting | Meaning |
|---|---|
| `DATA_DIR` | Persistent data: accounts, chats and settings are stored in `~/open-webui/data`. |
| `OPENAI_API_BASE_URL` | The vLLM API endpoint. Both services run on the same server, so the address is `127.0.0.1`. |
| `OPENAI_API_KEY` | The vLLM API key, read from the key file. Open WebUI sends it with every request to vLLM. |
| `ENABLE_OLLAMA_API=false` | Switches off the Ollama connection, which is not used. |
| `--host 127.0.0.1 --port 8080` | Listen only on the loopback address, port 8080. |

> [!NOTE]
> - Always start Open WebUI from `~/open-webui`. It writes a file `.webui_secret_key` into the directory you start it from and needs the same file at every start.
> - The first start takes one to two minutes. It downloads a small helper model from Hugging Face; this is not the Qwen model.
> - The connection settings are read from the environment variables at the first start and then saved in the database. To change them later, use the admin settings in the browser (10.4).
> - A warning about `ffmpeg` can be ignored; it concerns audio features only.

### 10.3 Open it in your browser

🟩 Run on: **Remote GPU server**

```bash
curl -s http://127.0.0.1:8080/health
```

✅ **Success:** `{"status":true}`. If the connection fails, Open WebUI is still starting: wait and try again.

Then open `http://localhost:8080` in the browser on your computer. Open WebUI listens only on the server, and your SSH connection forwards port 8080 to it (Step 1.4).

### 10.4 Create the admin account and check the setup

The labels below are from the English interface of Open WebUI 0.13.5. The interface follows the language of your browser.

1. Click **Get started**. Enter a name, an email address and a password, and click **Create Admin Account**. The first account becomes the administrator. After it exists, public sign-up is switched off automatically. The email address is the login name. Choose a strong password and do not reuse one.
2. Close the "What's New" window with **Okay, Let's Go!**
3. The model selector in the chat box already shows `qwen3-8b`. Type `Explain the SIR epidemic model in simple terms.` and press <kbd>Enter</kbd>. ✅ **Success:** the answer appears word by word.
4. Check the connection: click your user icon (bottom left) → **Admin Panel** → **Settings** → **Connections**. Under "Manage OpenAI API Connections" you see `http://127.0.0.1:8000/v1`, and "Ollama API" is off. The settings page is also at `http://localhost:8080/admin/settings`.
5. Check sign-up: on the same settings page open **Authentication**. **New Sign Ups** is off and **Default User Role** is `pending`.
6. Recommended: on the same settings page open **General** (under "Admin") and switch **Community Sharing** off, then click **Save**. Chats then cannot be shared to the public Open WebUI community site.

### 10.5 Give researchers access

1. Make the model available: **Admin Panel** → **Settings** → **Models**. In the row `qwen3-8b`, open the **⋯** menu and click **Make Public**. The label next to the model changes from `Private` to `Public`. Until you do this, only administrators can see the model.
2. Create one account per researcher: **Admin Panel** → **Users** → **Add User**. Keep the role **User**, enter the name, email address and an initial password, and click **Save**.
3. Send each researcher their login through a channel approved by your institution, and ask them to change the password after the first login (user icon → **Settings** → **Account**).

Do not create shared accounts, and do not give researchers the administrator role.

<div align="right">

[← Step 9](#step-9) · [All steps](#steps) · [Step 11 →](#step-11)

</div>

<a id="step-11"></a>

## Step 11: Share Open WebUI with other researchers

> 🎯 **Goal:** authorized researchers use the same Open WebUI from their own computers, each with their own account.

There are two ways to share:

- **In this workshop: one SSH tunnel per researcher.** Nothing is opened to the network. This is the method below.
- **For longer use: an institution-approved setup**, such as a private network (VPN) or an authenticated HTTPS endpoint operated by your IT department. This is outside the scope of this tutorial. Do not open ports 8080 or 8000 in a firewall or security group yourself.

Prerequisites: vLLM (Step 5) and Open WebUI (Step 10) are running, and the researcher has an account (10.5).

### 11.1 Researcher: create an SSH key

🟦 Run on: **Local computer**

```bash
ssh-keygen -t ed25519 -f ~/.ssh/llm_workshop -C "llm-workshop"
cat ~/.ssh/llm_workshop.pub
```

Send the printed line (the public key) to the admin. Skip this if you already did it in 8.1.

### 11.2 Admin: authorize the key for Open WebUI only

Run the first line alone. Then paste the researcher's public key and press <kbd>Enter</kbd>.

🟩 Run on: **Remote GPU server**

```bash
read -r RESEARCHER_PUBKEY
```

🟩 Run on: **Remote GPU server**

```bash
echo "command=\"/bin/false\",restrict,port-forwarding,permitopen=\"127.0.0.1:8080\" $RESEARCHER_PUBKEY" >> ~/.ssh/authorized_keys
tail -n 1 ~/.ssh/authorized_keys
```

✅ **Success:** the last line of the file starts with `command=` and ends with the researcher's key.

This key can only forward to Open WebUI on port 8080. It cannot open a shell and cannot reach the vLLM API on port 8000. For a researcher who needs both the web interface and the API (Step 8), use one line with both permissions instead of two lines: `permitopen="127.0.0.1:8080",permitopen="127.0.0.1:8000"`. To remove access later, delete the researcher's line from `~/.ssh/authorized_keys`.

### 11.3 Researcher: save the connection

Replace the address with the one the admin gave you. Skip this if you already did it in 8.3.

🟦 Run on: **Local computer**

```bash
SERVER_ADDRESS="my-machine.example.edu"
SERVER_USER="ubuntu"
cat >> ~/.ssh/config <<EOF

Host llm-gpu
    HostName $SERVER_ADDRESS
    User $SERVER_USER
    IdentityFile ~/.ssh/llm_workshop
    IdentitiesOnly yes
    ServerAliveInterval 60
EOF
chmod 600 ~/.ssh/config
```

### 11.4 Researcher: open the tunnel and log in

🔵 Run on: **Additional local terminal** (must stay open)

```bash
ssh -N -L 8080:127.0.0.1:8080 llm-gpu
```

Open `http://localhost:8080` in your browser. Sign in with the email address and password of your own account, select `qwen3-8b` and send a message.

### 11.5 Two researchers at the same time

Researcher A and Researcher B each follow 11.1–11.4 on their own computer and sign in with their own account. Both chat with the same model at the same time. Each of them sees only their own chat history.

To rehearse this alone, sign in as Researcher A in a normal browser window and as Researcher B in a private window.

### 11.6 What to check before you share

- **Separate accounts.** One account per person. Chats belong to the account that created them.
- **Conversations.** Researchers cannot see each other's chats. Administrators can open the chats of all users by default; tell your researchers. To switch this off, run `export ENABLE_ADMIN_CHAT_ACCESS=false` before `open-webui serve`.
- **Registration.** New sign-ups stay off (10.4). Only the admin creates accounts.
- **Backend API.** Researchers who only use the browser get access to port 8080 only, and they do not need the vLLM API key.
- **Credentials.** No passwords, API keys or private keys in documents, chat messages, code or this repository.

Confirm with your RONIN or AWS administrator:

- That SSH (port 22) can be reached from the networks your researchers use, or that they must use a VPN.
- That adding researchers' SSH keys to this machine is permitted, or which access method your institution requires instead.
- Whether a private network or authenticated HTTPS endpoint must be used instead of SSH tunnels.
- Which kinds of data may be processed on this server.

<div align="right">

[← Step 10](#step-10) · [All steps](#steps) · [Step 12 →](#step-12)

</div>

<a id="step-12"></a>

## Step 12: Manage and stop the deployment

> 🎯 **Goal:** keep the services running without an open terminal, check them, stop them, and stop paying for the GPU.

Three actions are easy to confuse:

| Action | What happens |
|---|---|
| Closing the terminal or losing the SSH connection | vLLM and Open WebUI keep running, because they run inside tmux. The server keeps running and keeps costing money. |
| Stopping a process (<kbd>Ctrl</kbd>+<kbd>C</kbd>) | That service stops and releases its GPU memory. The model files, the environments and the Open WebUI data stay on the disk. The server keeps running. |
| Stopping the cloud instance | All processes end and billing for the GPU machine stops. The disk and everything on it is kept, and the storage is still charged. |

### 12.1 Disconnect, reconnect and check the status

Close the Open WebUI tab in your browser first: the SSH connection ends only when nothing uses the forwarded ports. Then leave the server. Both services keep running.

🟩 Run on: **Remote GPU server**

```bash
exit
```

Later, connect again and check:

🟦 Run on: **Local computer**

```bash
ssh llm-gpu
```

🟩 Run on: **Remote GPU server**

```bash
tmux ls
curl -s -o /dev/null -w "%{http_code}\n" http://127.0.0.1:8000/health
curl -s http://127.0.0.1:8080/health
nvidia-smi
```

✅ **Success:** `tmux ls` lists the sessions `vllm` and `webui`; the first `curl` prints `200`; the second prints `{"status":true}`; `nvidia-smi` shows the GPU memory in use and the vLLM process.

### 12.2 Stop the services

Stop Open WebUI first, then vLLM. For each one: attach, press <kbd>Ctrl</kbd>+<kbd>C</kbd>, wait for the prompt, and type `exit` to close the session.

🟩 Run on: **Remote GPU server**

```bash
tmux attach -t webui
```

🟩 Run on: **Remote GPU server**

```bash
tmux attach -t vllm
```

Check that the GPU memory was released:

🟩 Run on: **Remote GPU server**

```bash
nvidia-smi --query-gpu=memory.used --format=csv
```

✅ **Success:** the value is close to 0 MiB.

### 12.3 Start the services again

Starting vLLM again does not download anything: the weights are loaded from `~/models/Qwen3-8B`.

🟩 Run on: **Remote GPU server**

```bash
tmux new -s vllm
```

🟢 Run on: **Additional remote terminal** (tmux session `vllm`)

```bash
cd ~/llm_deployment_workshop
source .venv/bin/activate
export VLLM_API_KEY="$(cat ~/.vllm_api_key)"
vllm serve ~/models/Qwen3-8B \
  --served-model-name qwen3-8b \
  --host 127.0.0.1 \
  --port 8000 \
  --dtype bfloat16 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.90 \
  --tensor-parallel-size 1 \
  --default-chat-template-kwargs '{"enable_thinking": false}' \
  --enable-auto-tool-choice \
  --tool-call-parser hermes
```

Detach with <kbd>Ctrl</kbd>+<kbd>b</kbd>, then <kbd>d</kbd>. Then start Open WebUI:

🟩 Run on: **Remote GPU server**

```bash
tmux new -s webui
```

🟢 Run on: **Additional remote terminal** (tmux session `webui`)

```bash
cd ~/open-webui
source .venv/bin/activate
export DATA_DIR="$HOME/open-webui/data"
export OPENAI_API_BASE_URL="http://127.0.0.1:8000/v1"
export OPENAI_API_KEY="$(cat ~/.vllm_api_key)"
export ENABLE_OLLAMA_API=false
open-webui serve --host 127.0.0.1 --port 8080
```

Detach again with <kbd>Ctrl</kbd>+<kbd>b</kbd>, then <kbd>d</kbd>. Open WebUI starts with the accounts, chats and settings that it saved before.

### 12.4 Stop the cloud instance

Stopping the services does not stop the costs. When you are done for the day, stop the machine:

- **RONIN:** use the stop button of the machine on the Machine Summary page. RONIN can also stop machines on a schedule (Smart Schedule).
- **AWS EC2:** select the instance, then **Instance state** → **Stop instance**.

After a stop:

- You no longer pay for the GPU machine, but you still pay for the storage attached to it until you delete it.
- The model files, both Python environments and the Open WebUI data are kept. After you start the machine again, repeat 12.3. Nothing has to be downloaded or installed again.
- On AWS, the public address of an instance usually changes when it is started again. Update `HostName` in `~/.ssh/config` on your computer.

> [!CAUTION]
> **Terminating** an instance (AWS) or **deleting** a machine (RONIN) is different from stopping it: it removes the disk, including the model and all Open WebUI data.

<div align="right">

[← Step 11](#step-11) · [All steps](#steps) · [Step 13 →](#step-13)

</div>

<a id="step-13"></a>

## Step 13: Troubleshooting

| On the server | Connecting and calling |
|---|---|
| [13.1 GPU not detected](#ts-1) | [13.7 API connection refused](#ts-7) |
| [13.2 NVIDIA driver or CUDA incompatibility](#ts-2) | [13.8 Incorrect model name](#ts-8) |
| [13.3 Python dependency installation failure](#ts-3) | [13.9 API authentication failure](#ts-9) |
| [13.4 Model download failure](#ts-4) | [13.10 Open WebUI cannot connect to vLLM](#ts-10) |
| [13.5 Insufficient disk space](#ts-5) | [13.11 SSH tunnel and port conflicts](#ts-11) |
| [13.6 CUDA out-of-memory](#ts-6) |  |

<a id="ts-1"></a>

### 13.1 GPU not detected

`nvidia-smi` is not found, or it reports that it cannot communicate with the NVIDIA driver. Either the machine has no GPU, or the image has no NVIDIA driver.

🟩 Run on: **Remote GPU server**

```bash
lspci | grep -i nvidia
nvidia-smi
```

- No output from `lspci`: the machine type has no GPU. Create a new machine with a GPU type (Step 1).
- `lspci` lists an NVIDIA device but `nvidia-smi` fails: the driver is missing or not loaded. Try `sudo reboot`. If that does not help, create the machine again from an image with NVIDIA drivers (Step 1); that is faster than installing a driver by hand.

<a id="ts-2"></a>

### 13.2 NVIDIA driver or CUDA incompatibility

`torch.cuda.is_available()` prints `False`, or vLLM stops at startup with a CUDA or driver error. The usual cause is a driver older than 580, which cannot run the CUDA 13.0 build of PyTorch.

🟩 Run on: **Remote GPU server** (in `~/llm_deployment_workshop`, environment active)

```bash
nvidia-smi --query-gpu=driver_version --format=csv,noheader
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

- Driver older than 580: create the machine from a current Deep Learning image, or ask your administrator to update the driver. Do not install a CUDA toolkit; it is not needed and does not fix this.
- The PyTorch version does not end in `+cu130`: run the `uv pip install` command from Step 3.4 again.

<a id="ts-3"></a>

### 13.3 Python dependency installation failure

Typical causes: the environment is not active, another Python tool is interfering, the disk is full, or the download was interrupted.

🟩 Run on: **Remote GPU server**

```bash
cd ~/llm_deployment_workshop
which python
python --version
df -h ~
```

`which python` must point into `llm_deployment_workshop/.venv`, and the version must be 3.12. If the prompt shows `(base)`, Conda is active: run `conda deactivate` first. To start over, delete the environment and repeat Steps 3.3 and 3.4:

🟩 Run on: **Remote GPU server**

```bash
cd ~/llm_deployment_workshop
rm -rf .venv
```

<a id="ts-4"></a>

### 13.4 Model download failure

The download stops or reports a connection error. The cause is usually the network, or a server that is not allowed to reach `huggingface.co`.

🟩 Run on: **Remote GPU server**

```bash
curl -sI https://huggingface.co | head -n 1
df -h ~
```

- The first command prints an HTTP status line: the site is reachable. Run the `hf download` command from Step 4 again; it continues where it stopped.
- No answer: outbound internet access is blocked. Ask your administrator.
- The disk is full: see 13.5.

<a id="ts-5"></a>

### 13.5 Insufficient disk space

An error contains `No space left on device`.

🟩 Run on: **Remote GPU server**

```bash
df -h ~
du -sh ~/models ~/.cache
```

Free space with `uv cache clean`, or delete an incomplete model directory with `rm -rf ~/models/Qwen3-8B` and download it again. If the disk is simply too small, enlarge the volume in RONIN or the AWS console (you may need your administrator), reboot the server, and check `df -h ~` again.

<a id="ts-6"></a>

### 13.6 CUDA out-of-memory

vLLM stops while loading with an out-of-memory error. The GPU is too small for the model, something else is using GPU memory, or the context length is too large for the memory that is left.

🟩 Run on: **Remote GPU server**

```bash
nvidia-smi
```

- Another process is listed at the bottom of the table: stop it. An old vLLM that is still running can be stopped with `pkill -f "vllm serve"`.
- Otherwise reduce the KV cache that vLLM needs: change `--max-model-len 8192` to `--max-model-len 4096`.
- A model that is larger than the GPU memory needs a larger GPU, several GPUs or a quantized version (see [Model and hardware](#model)).

<a id="ts-7"></a>

### 13.7 API connection refused

`curl` reports that it failed to connect to port 8000. Nothing is listening on that port: vLLM is not started, is still loading the model, or has stopped with an error.

🟩 Run on: **Remote GPU server**

```bash
ss -ltn | grep -E ':8000|:8080'
tmux ls
```

- No line for `:8000`: read the vLLM log with `tmux attach -t vllm`. If it is still loading, wait. If it shows an error, fix that and start vLLM again. If `tmux ls` lists no session named `vllm`, start vLLM (Step 12.3).
- On a local computer, the same error means that the SSH tunnel is not running (see 13.11).

<a id="ts-8"></a>

### 13.8 Incorrect model name

The API answers with HTTP 404 and a message that the model does not exist. The `model` field must be exactly the served model name, not the Hugging Face ID and not the directory path.

🟩 Run on: **Remote GPU server** (with `VLLM_API_KEY` set)

```bash
curl -s http://127.0.0.1:8000/v1/models \
  -H "Authorization: Bearer $VLLM_API_KEY" | python3 -m json.tool
```

Use the value of `id` (`qwen3-8b`) in your request, or set `VLLM_MODEL` to it for the Python example.

<a id="ts-9"></a>

### 13.9 API authentication failure

The API answers with HTTP 401. The key is missing or does not match the key that vLLM was started with. Environment variables are not shared between terminals.

🟩 Run on: **Remote GPU server**

```bash
echo ${#VLLM_API_KEY}
```

This prints the length of the key without showing it. The expected value is `48`. If it prints `0`, set the variable: on the server with `export VLLM_API_KEY="$(cat ~/.vllm_api_key)"`, on a researcher's computer with the command from Step 8.5. If you create a new key, restart vLLM and enter the new key in the Open WebUI connection settings (13.10).

<a id="ts-10"></a>

### 13.10 Open WebUI cannot connect to vLLM

The model selector is empty, or a message returns a connection error. First test vLLM directly from the server:

🟩 Run on: **Remote GPU server**

```bash
curl -s http://127.0.0.1:8000/v1/models \
  -H "Authorization: Bearer $(cat ~/.vllm_api_key)" | python3 -m json.tool
```

- This fails: vLLM is the problem. See 13.7 and 13.9.
- This works, but Open WebUI shows no model: open **Admin Panel** → **Settings** → **Connections** and click the gear icon of the connection. The URL must be `http://127.0.0.1:8000/v1`, including `/v1`, and the key must be the content of `~/.vllm_api_key`. Changing the environment variables has no effect after the first start; change the values here.
- The admin sees the model, but a researcher does not: make the model public (Step 10.5).

<a id="ts-11"></a>

### 13.11 SSH tunnel and port conflicts

| Message | Meaning | Fix |
|---|---|---|
| `Address already in use` when you connect or start a tunnel | Another program on your computer, often an older SSH connection, already uses that local port. | Close the old connection, or use another local port (below). |
| `open failed: connect failed: Connection refused` in the SSH terminal, and the browser or `curl` reports a connection reset | The service on the server is not running. | Ask the admin to check Step 12.1. |
| `open failed: administratively prohibited` in the tunnel terminal | Your SSH key is not allowed to forward to that port. | Ask the admin (Steps 8.2 and 11.2). |
| `Permission denied (publickey)` | The server does not know your key, or SSH used a different key. | Check `IdentityFile` in `~/.ssh/config`; ask the admin to add your public key. |
| The connection times out | Port 22 of the server cannot be reached from your network. | Ask your administrator about network or VPN requirements. |

Find out what uses a local port:

🟦 Run on: **Local computer**

```bash
lsof -nP -iTCP:8000 -sTCP:LISTEN
lsof -nP -iTCP:8080 -sTCP:LISTEN
```

Use different local ports if 8000 or 8080 are taken. The number before the first colon is the port on your computer:

🔵 Run on: **Additional local terminal** (must stay open)

```bash
ssh -N -L 18000:127.0.0.1:8000 -L 18080:127.0.0.1:8080 llm-gpu
```

Then open `http://localhost:18080` in the browser, and for the Python example run `export VLLM_BASE_URL="http://127.0.0.1:18000/v1"`.

The admin changes the local ports in `~/.ssh/config` instead: replace the first number of the two `LocalForward` lines, for example `LocalForward 18080 127.0.0.1:8080`, and connect again.

<div align="right">

[← Step 12](#step-12) · [All steps](#steps) · [Back to top ↑](#readme-top)

</div>

---

<a id="validation"></a>

## Validation status

> [!IMPORTANT]
> This tutorial separates what was executed from what was only checked against official documentation. **The complete workflow has not yet been run on a GPU server.**

Executed on a local computer without a GPU (macOS, 8 December 2026):

- `examples/inference.py` with the OpenAI SDK 3.66.0 and Python 3.12, against a local mock of the OpenAI-compatible API (success, missing key, wrong key, wrong model name).
- The `curl` requests of Steps 6 and 9 and the concurrency loop, against the same mock, not against vLLM.
- uv 0.13.13: `uv venv`, `uv pip install "openai==3.66.0"`, and dependency resolution of the two install commands in Steps 3.4 and 10.1 for Linux x86_64 and Python 3.12.
- `hf download` with the pinned revision: a dry run for the complete model and a real download of its small configuration files.
- Open WebUI 0.13.5, installed with uv and connected to the mock API: connection through environment variables, first admin account, automatic closing of sign-up, **Add User**, **Make Public**, separate chat histories for two accounts, and data kept across a restart. The interface labels in Steps 10 and 11 come from this run.
- The restricted SSH key options and `ssh -N -L` tunnels of Steps 8 and 11, against a local test SSH server.

Executed over SSH on a RONIN machine (Ubuntu 22.04, 8 December 2026), without starting vLLM or Open WebUI:

- The SSH alias of Step 1.4: one connection runs commands on the server and at the same time forwards a local port to a service that listens on the server's `127.0.0.1`.
- tmux as used in Steps 5, 10 and 12: a session keeps running after the SSH connection closes, and a variable exported inside a session is not set outside it.

Checked against official documentation and source code only, and still to be confirmed on a GPU server:

- Step 1 (RONIN and AWS console) and the outputs of Step 2.
- Step 3.4 and 3.5: installing vLLM 0.34.0 with CUDA 13.0 on Linux, and `vllm download-kernels`.
- Step 4: the full 16.4 GB download.
- Step 5: `vllm serve` with all its options, loading time and memory use.
- Steps 6, 7 and 9 against a real vLLM server, and Step 10 with Open WebUI connected to vLLM.
- Step 12 (stopping and restarting the services, stopping the instance), the error messages in Step 13, and the larger-model variants.

<a id="security"></a>

## Security notes

- vLLM and Open WebUI are bound to `127.0.0.1`. Do not change this to `0.0.0.0` and do not open their ports in a firewall or security group.
- Access requires both an authorized SSH key and an API key or an Open WebUI account.
- Never commit credentials, private keys or API tokens. The `.gitignore` of this repository excludes the usual files, but it cannot replace care.
- Create Open WebUI accounts only for authorized researchers, keep sign-up off, and give the administrator role to as few people as possible.
- Use public or synthetic examples only. Do not use actual patient records or sensitive research data in the workshop.
- Hosting a model yourself does not by itself satisfy HIPAA or the compliance requirements of your institution. Ask your institution before you work with regulated data.

<a id="refs"></a>

## References

- RONIN: [Creating an AI Machine](https://blog.ronin.cloud/create-an-ai-machine/), [Create a machine](https://blog.ronin.cloud/create-a-machine/), [Connect with SSH](https://blog.ronin.cloud/connect-to-linux-ssh/), [Port forwarding with SSH](https://blog.ronin.cloud/port-forwarding-with-ssh/), [RONIN LINK](https://blog.ronin.cloud/ronin-link/)
- AWS: [Accelerated computing instance types](https://docs.aws.amazon.com/ec2/latest/instancetypes/ac.html), [AWS Deep Learning AMIs](https://docs.aws.amazon.com/dlami/latest/devguide/what-is-dlami.html), [Stop and start EC2 instances](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/Stop_Start.html)
- NVIDIA: [CUDA Toolkit release notes (driver compatibility)](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html)
- uv: [Installation](https://docs.astral.sh/uv/getting-started/installation/), [Using uv with PyTorch](https://docs.astral.sh/uv/guides/integration/pytorch/)
- PyTorch: [Get started](https://pytorch.org/get-started/locally/)
- Hugging Face Hub: [Command line interface](https://huggingface.co/docs/huggingface_hub/guides/cli)
- Qwen: [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B), [Qwen3-32B](https://huggingface.co/Qwen/Qwen3-32B), [Qwen3-30B-A3B](https://huggingface.co/Qwen/Qwen3-30B-A3B), [Qwen3-32B-AWQ](https://huggingface.co/Qwen/Qwen3-32B-AWQ)
- vLLM: [Installation](https://docs.vllm.ai/en/stable/getting_started/installation/gpu/), [Quickstart](https://docs.vllm.ai/en/stable/getting_started/quickstart/), [OpenAI-compatible server](https://docs.vllm.ai/en/stable/serving/openai_compatible_server/), [Supported models](https://docs.vllm.ai/en/stable/models/supported_models/), [Security](https://docs.vllm.ai/en/stable/usage/security/)
- Open WebUI: [Quick start](https://docs.openwebui.com/getting-started/quick-start/), [Starting with vLLM](https://docs.openwebui.com/getting-started/quick-start/connect-a-provider/starting-with-vllm/), [Environment variables](https://docs.openwebui.com/reference/env-configuration/)
- OpenAI Python SDK: [openai-python](https://github.com/openai/openai-python)
