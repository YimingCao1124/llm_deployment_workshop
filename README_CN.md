<a id="readme-top"></a>

<div align="center">

# LLM 部署 Workshop

**Qwen + vLLM + Open WebUI**

[English](README.md) | **简体中文**

[你将搭建什么](#build) · [步骤一览](#steps) · [开始之前](#prerequisites) · [模型与硬件](#model) · [故障排查](#step-13) · [参考资料](#refs)

</div>

这是一份动手教程（60–90 分钟）：在一台 RONIN 或 AWS 的 GPU 服务器上部署开源权重的 Qwen 模型，用 vLLM 以 OpenAI 兼容 API 的形式提供服务，用 Python 调用它，并通过 Open WebUI 分享给其他研究者。

每一条命令都写在文档里，由你自己逐条执行，没有任何步骤藏在安装脚本中。

<a id="build"></a>

## 你将搭建什么

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
flowchart TB
    ra["<b>研究者 A</b><br/>浏览器 / Python"]
    rb["<b>研究者 B</b><br/>浏览器 / Python"]
    rc["<b>研究者 C</b><br/>浏览器 / Python"]
    tunnel(["每位研究者一条 SSH tunnel"])

    subgraph server["一台 GPU 服务器"]
        direction TB
        webui["<b>Open WebUI</b><br/>127.0.0.1:8080<br/>账号和对话历史"]
        vllm["<b>vLLM</b><br/>127.0.0.1:8000<br/>唯一的推理引擎"]
        weights[("<b>Qwen 权重</b><br/>~/models/Qwen3-8B<br/>位于持久化磁盘")]
        webui -- "OpenAI 兼容 API + API key" --> vllm
        vllm -. "权重只加载一次到 GPU 显存" .-> weights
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

模型只加载一次，所有人共用。两个服务都只监听服务器的回环地址（`127.0.0.1`），因此只能从服务器本机或通过 SSH 访问。

<a id="steps"></a>

## 步骤一览

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300, "minNodeWidth": 0, "rankSpacing": 36}}}%%
flowchart LR
    p1("<b>准备服务器</b><br/>第 1–3 步")
    p2("<b>部署模型</b><br/>第 4–5 步")
    p3("<b>调用 API</b><br/>第 6–8 步")
    p4("<b>分享给研究者</b><br/>第 9–11 步")
    p5("<b>运维与排查</b><br/>第 12–13 步")
    p1 --> p2 --> p3 --> p4 --> p5
    spacer[" <br/> <br/> "]
    classDef phase fill:#f1f5f9,stroke:#64748b,color:#0f172a
    class p1,p2,p3,p4,p5 phase
    style spacer fill:none,stroke:none
```

| 阶段 | 步骤 | 谁来做 |
|---|---|---|
| **准备服务器** | [1 · 创建并连接 GPU 服务器](#step-1) | 管理员 |
|  | [2 · 检查环境](#step-2) | 管理员 |
|  | [3 · 安装 uv 并配置 Python 环境](#step-3) | 管理员 |
| **部署模型** | [4 · 从 Hugging Face 下载模型权重](#step-4) | 管理员 |
|  | [5 · 用 vLLM 启动模型服务](#step-5) | 管理员 |
| **调用 API** | [6 · 用 curl 测试 API](#step-6) | 管理员 |
|  | [7 · 用 Python 调用模型](#step-7) | 管理员 |
|  | [8 · 访问其他研究者部署的模型](#step-8) | 研究者 |
| **分享给研究者** | [9 · 同时服务多位研究者](#step-9) | 管理员 |
|  | [10 · 安装并配置 Open WebUI](#step-10) | 管理员 |
|  | [11 · 把 Open WebUI 分享给其他研究者](#step-11) | 管理员和研究者 |
| **运维与排查** | [12 · 管理和停止部署](#step-12) | 管理员 |
|  | [13 · 故障排查](#step-13) | 所有人 |

<a id="prerequisites"></a>

## 开始之前

你需要：

- 一个 RONIN 项目或 AWS 账号，并且有权限启动 GPU 机器。机器运行期间会产生费用（见第 12 步）。
- 一台本地电脑，带终端、`ssh`、`git`、`curl` 和浏览器。本地命令按 macOS 和 Linux 编写；Windows 用户请在 WSL（Ubuntu）里执行。
- 基本的 Python 知识。不要求有 Linux、云或 GPU 经验。

> [!IMPORTANT]
> 本 workshop 只使用公开数据或合成的示例数据。不要输入患者记录或敏感的研究数据。

### 每条命令在哪里运行

每个命令块都带有以下标签之一：

| 标签 | 含义 |
|---|---|
| 🟦 **Local computer** | 你自己的笔记本或台式机上的终端。 |
| 🟩 **Remote GPU server** | 你在 GPU 服务器上的 SSH 会话。 |
| 🟢 **Additional remote terminal** | 服务器上的一个 tmux 会话，vLLM 或 Open WebUI 在其中运行。 |
| 🔵 **Additional local terminal** | 本地电脑上另开的一个终端窗口，用来运行需要一直开着的 SSH tunnel。 |

蓝色表示你自己的电脑，绿色表示服务器。方块是你在那里的第一个终端，圆点是另外的终端。

文中有两种角色。**管理员（admin）** 负责部署模型（第 1–7 步和第 9–12 步）。**研究者（researcher）** 只使用管理员已经部署好的模型（第 8 步和第 11 步）。

### 本教程使用的名称

| 项目 | 值 |
|---|---|
| 服务器的 SSH 别名 | `llm-gpu` |
| 服务器上的仓库目录 | `~/llm_deployment_workshop` |
| vLLM 的 Python 环境 | `~/llm_deployment_workshop/.venv` |
| 模型目录 | `~/models/Qwen3-8B` |
| 对外的模型名（served model name） | `qwen3-8b` |
| vLLM API | `http://127.0.0.1:8000/v1` |
| API key | 文件 `~/.vllm_api_key`，变量 `VLLM_API_KEY` |
| Open WebUI 目录 | `~/open-webui`（环境在 `.venv`，数据在 `data`） |
| Open WebUI 地址 | `http://127.0.0.1:8080` |
| tmux 会话 | `vllm`、`webui` |

### 软件版本

| 组件 | 版本 |
|---|---|
| Python（两个环境） | 3.12 |
| uv | 0.13.13 |
| vLLM | 0.34.0（会安装 PyTorch 2.14.0 的 CUDA 13.0 版本） |
| huggingface_hub（`hf` 命令） | 2.6.0 |
| OpenAI Python SDK | 3.66.0 |
| Open WebUI | 0.13.5 |
| 服务器上的 NVIDIA 驱动 | 580 或更新 |
| 模型 | `Qwen/Qwen3-8B`，revision `b968826d9c46dd6066d109eabc6255188de91218` |

<a id="model"></a>

## 模型与硬件

**主模型：[`Qwen/Qwen3-8B`](https://huggingface.co/Qwen/Qwen3-8B)。** 这是一个 82 亿参数的对话模型，以 BF16 精度发布，许可证为 Apache-2.0。它不是 gated 模型，不需要 Hugging Face 账号。它在 vLLM 的支持模型列表中。

GPU 显存被三部分占用：

| 部分 | Qwen3-8B | 原因 |
|---|---|---|
| 权重 | 磁盘上 16.4 GB，加载到显存约 15.3 GiB | BF16 每个参数占 2 字节：82 亿 × 2 字节。 |
| KV cache | 每个 token 约 0.14 MiB，一个占满 8,192 token 的请求约 1.1 GiB | vLLM 会为每个正在处理的请求的每个 token 保存中间结果。上下文越长、同时进行的请求越多，占用越大。 |
| 运行时开销 | 大约 1–2 GiB（估算） | CUDA 库和计算时的工作内存。 |

因此，一块标称“24 GB”的 GPU 就足够运行 Qwen3-8B：约 15.3 GiB 的权重，加上几 GiB 由所有请求共用的 KV cache。16 GB 的 GPU 放不下 BF16 权重。

推荐机器（AWS 实例类型；RONIN 里的“machine type”是同一批类型）：

| 模型 | 所需 GPU | 示例 | 磁盘 |
|---|---|---|---|
| `Qwen/Qwen3-8B`（BF16，本教程） | 1 块 24 GB 的 GPU，32 GiB 内存 | `g5.2xlarge`（1× A10G）、`g6.2xlarge`（1× L4） | 150 GB |
| `Qwen/Qwen3-32B`（BF16） | 显存合计 80 GB 或以上 | `p5.4xlarge`（1× H100 80 GB）、`g7e.2xlarge`（1× 96 GB）、`g6e.12xlarge`（4× L40S 48 GB） | 300 GB |
| `Qwen/Qwen3-32B-AWQ`（4-bit 量化） | 1 块 48 GB 的 GPU | `g6e.2xlarge`（1× L40S） | 150 GB |

<a id="larger-model"></a>

### 改用 30B–32B 模型

流程完全相同，只有以下几处不同：

<details>
<summary><b>展开查看这四处改动，以及关于更大模型的说明</b></summary>

1. **机器（第 1 步）。** [`Qwen/Qwen3-32B`](https://huggingface.co/Qwen/Qwen3-32B) 有 328 亿参数：磁盘上 65.5 GB，显存约 61 GiB，KV cache 每个 token 约 0.25 MiB。请从上表中选择机器。
2. **下载（第 4 步）。** 改用这条命令：

   🟩 运行位置：**Remote GPU server**

   ```bash
   hf download Qwen/Qwen3-32B --revision 9216db5781bf21249d130ec9da846c4624c16137 --local-dir ~/models/Qwen3-32B
   ```

3. **启动服务（第 5 步）。** 修改模型路径和对外的模型名。在 4 块 GPU 的机器上，设置 `--tensor-parallel-size 4`，把模型拆分到 4 块 GPU 上；在单块大显存 GPU 上保持 `1`。

   🟢 运行位置：**Additional remote terminal**（tmux 会话 `vllm`）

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

4. **客户端（第 6–11 步）。** 请求里的模型名用 `qwen3-32b` 代替 `qwen3-8b`。运行 Python 示例前先执行 `export VLLM_MODEL="qwen3-32b"`。

选择更大模型时的两点说明：

- **总参数量与激活参数量。** [`Qwen/Qwen3-30B-A3B`](https://huggingface.co/Qwen/Qwen3-30B-A3B) 是 mixture-of-experts（MoE）模型：总参数 305 亿，每个 token 实际激活约 33 亿。显存取决于总参数量（61.1 GB 的权重必须全部加载），所以它需要和 Qwen3-32B 同一档的机器；速度取决于激活参数量，所以它生成得更快。
- **多 GPU 与量化。** 权重在单块 GPU 上放不下时，用多块 GPU 加 `--tensor-parallel-size`。只有一块中等显存的 GPU 时，用量化模型，例如 [`Qwen/Qwen3-32B-AWQ`](https://huggingface.co/Qwen/Qwen3-32B-AWQ)（19.3 GB，revision `0499c3ac83fdef8810b907a23894ba91e95eddd8`）；它用一部分精度换取显存。使用这个模型时，要从启动命令中去掉 `--dtype bfloat16`。

</details>

更大模型的这些配置是根据官方文档和模型元数据推算的，本教程没有实际运行过。

---

<a id="step-1"></a>

## 第 1 步：创建并连接 GPU 服务器

> 🎯 **目标**：一台正在运行的 GPU 服务器，以及从你的电脑到它的可用 SSH 连接。

### 1.1 创建服务器

无论用哪个平台，服务器都需要满足：

- Ubuntu 22.04 或 24.04（x86_64），并且**已预装 NVIDIA 驱动**，版本 580 或更新。
- 一块 24 GB 显存的 GPU 和 32 GiB 内存，例如 `g5.2xlarge` 或 `g6.2xlarge`。
- 至少 150 GB 的磁盘。
- 一个 SSH key，并且 SSH（22 端口）只对你本人或所在机构的网络开放。不需要开放其他入站端口。

**方案 A：RONIN（各机构配置不同）。** 谁可以创建 GPU 机器、有哪些机器类型和预算、可以从哪些网络连接，都由你所在的机构决定。如果下面某一项在你的界面里没有，请联系 RONIN 管理员。

1. 登录你所在机构的 RONIN，进入你的项目。
2. 打开 **New AI Machine**。只有项目启用了 AI Machine 工具，才会有这个菜单项。
3. Base image：这些镜像基于 AWS Deep Learning AMI，已包含 NVIDIA 驱动。如果有不带框架的镜像就选它；本教程不需要 PyTorch 或 TensorFlow。如果选了带框架的镜像，RONIN 会在登录时自动激活该镜像自带的 Python 环境。这没有影响：本教程中的 `source .venv/bin/activate` 会切换到正确的环境。
4. Add an LLM：什么都不选。本 workshop 用 vLLM 提供模型服务。
5. Address：给机器起一个名字。完整地址是 `<machine-name>.<你所在机构的 RONIN 域名>`。
6. Machine type：`g5.2xlarge` 或 `g6.2xlarge`。
7. Storage：root drive 保持 150 GB（默认值）或更大。
8. SSH key：新建一个 key 或选择已有的。新建的 key 会以 `.pem` 文件的形式下载。
9. 检查配置并启动。机器显示为 running 之后，再等 5–10 分钟再首次连接。

**方案 B：AWS EC2。** 在 EC2 控制台选择 **Launch instance**，并设置：

1. AMI：搜索 `Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 24.04)`。
2. Instance type：`g5.2xlarge` 或 `g6.2xlarge`。你的账号需要在 “Running On-Demand G and VT instances” 这一项上有至少 8 个 vCPU 的配额。
3. Key pair：新建一个 key pair，并下载 `.pem` 文件。
4. Network settings：SSH 只允许来自 **My IP**。
5. Storage：150 GiB。
6. 启动实例，等待状态检查通过。

### 1.2 收集连接信息

你需要三个值：

| 值 | RONIN | AWS EC2 |
|---|---|---|
| 服务器地址 | `<machine-name>.<你所在机构的 RONIN 域名>` | 实例的 “Public IPv4 DNS” |
| 用户名 | `ubuntu` | `ubuntu` |
| 私钥文件 | 你下载的 `.pem` 文件 | 你下载的 `.pem` 文件 |

### 1.3 用 SSH 连接

把 key 文件移到 `~/.ssh`。把 `my-key.pem` 换成你的文件名。

🟦 运行位置：**Local computer**

```bash
mkdir -p ~/.ssh
chmod 700 ~/.ssh
mv ~/Downloads/my-key.pem ~/.ssh/my-key.pem
```

把三个值存到变量里。把地址和 key 路径换成你自己的。

🟦 运行位置：**Local computer**

```bash
SERVER_ADDRESS="my-machine.example.edu"
SERVER_USER="ubuntu"
KEY_PATH="$HOME/.ssh/my-key.pem"
```

收紧 key 文件的权限，并测试连接。SSH 命令的通用格式是 `ssh -i <私钥文件> <用户名>@<服务器地址>`。

🟦 运行位置：**Local computer**

```bash
chmod 600 "$KEY_PATH"
ssh -i "$KEY_PATH" "$SERVER_USER@$SERVER_ADDRESS" hostname
```

第一次连接时，SSH 会询问是否信任这台服务器：输入 `yes`。

✅ **成功的标志**：命令打印出服务器的主机名，然后回到本地提示符。

### 1.4 保存一个简短的别名

这样以后只需要输入 `ssh llm-gpu`。请在同一个终端里执行，因为那三个变量还在。

🟦 运行位置：**Local computer**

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

这两行 `LocalForward` 把两个端口转发到你的电脑：8000 对应 vLLM API（第 5 步），8080 对应 Open WebUI（第 10 步）。

现在打开接下来几步要用的会话。

🟦 运行位置：**Local computer**

```bash
ssh llm-gpu
```

✅ **成功的标志**：提示符变成类似 `ubuntu@...` 的样子。从现在起，这个终端就是 **Remote GPU server**。

创建机器（1.1）和机器地址取决于你所在的机构或 AWS 账号。从 `ssh` 开始的所有内容都是标准的 Linux 操作，在 RONIN 和 AWS 上完全一样。

<div align="right">

[全部步骤](#steps) · [第 2 步 →](#step-2)

</div>

<a id="step-2"></a>

## 第 2 步：检查环境

> 🎯 **目标**：在安装任何东西之前，确认这台服务器能跑通本 workshop。

🟩 运行位置：**Remote GPU server**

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

对照下表检查输出：

| 项目 | 要求 |
|---|---|
| 操作系统 | Ubuntu 22.04 或 24.04；`uname -m` 输出 `x86_64`。 |
| GPU | `nvidia-smi` 显示一张包含你的 GPU 的表格。 |
| GPU 显存 | `memory.total` 约为 22,000 MiB 或更多，并且 `memory.free` 与它接近（没有其他程序在占用 GPU）。 |
| 驱动 | `driver_version` 为 580 或更新。 |
| Python | 任意版本均可。第 3 步会安装独立的 Python 3.12。 |
| 磁盘 | `df -h ~` 的 `Avail` 一栏至少有 60 GB。 |
| 内存 | `free -h` 的 `total` 一栏约为 30 Gi 或更多。 |
| 工具 | 最后一条命令打印出四个路径，分别对应 `git`、`curl`、`tmux` 和 `openssl`。 |

> [!NOTE]
> 关于 CUDA：`nvidia-smi` 表头里的 “CUDA Version” 指的是**驱动所支持**的最高 CUDA 版本。它并不表示系统里装了 CUDA toolkit，你也不需要安装。PyTorch 自带所需的 CUDA 库，只要驱动足够新即可。vLLM 0.34.0 使用 CUDA 13.0 版本的 PyTorch，需要 580 或更新的驱动。

如果有不符合的地方：

- 没有 GPU，或找不到 `nvidia-smi`：见故障排查 13.1。
- 驱动版本低于 580：见故障排查 13.2。
- GPU 显存已被占用：`nvidia-smi` 表格底部会列出占用的进程。RONIN 的 AI Machine 预装了 Ollama，本 workshop 不使用它；如果它出现在列表里，用 `sudo systemctl stop ollama` 停掉。
- 缺少某个工具：先执行 `sudo apt-get update`，再执行 `sudo apt-get install -y git curl tmux openssl`。
- 磁盘空间不足：见故障排查 13.5。

<div align="right">

[← 第 1 步](#step-1) · [全部步骤](#steps) · [第 3 步 →](#step-3)

</div>

<a id="step-3"></a>

## 第 3 步：安装 uv 并配置 Python 环境

> 🎯 **目标**：一个隔离的 Python 3.12 环境，里面有 vLLM、Hugging Face 命令行工具和 OpenAI SDK。全程只使用 uv 这一个 Python 工具，不要与 Conda 或 Poetry 混用。

### 3.1 安装 uv

🟩 运行位置：**Remote GPU server**

```bash
curl -LsSf https://astral.sh/uv/0.13.13/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv --version
```

第一行把 uv 安装到 `~/.local/bin`。第二行让当前终端能找到它；之后新开的终端会自动找到。

✅ **成功的标志**：最后一行打印出以 `uv 0.13.13` 开头的版本号。

### 3.2 获取仓库

🟩 运行位置：**Remote GPU server**

```bash
git clone https://github.com/YimingCao1124/llm_deployment_workshop.git ~/llm_deployment_workshop
cd ~/llm_deployment_workshop
```

如果你使用的是托管在别处的仓库副本，请换成那个副本的 HTTPS clone 地址。

### 3.3 安装 Python 3.12 并创建环境

🟩 运行位置：**Remote GPU server**

```bash
uv python install 3.12
uv venv --python 3.12 --seed --managed-python
source .venv/bin/activate
which python
python --version
```

`uv python install` 会下载一个独立于系统 Python 的 Python 3.12。`uv venv` 在 `.venv` 里创建环境，`source .venv/bin/activate` 让当前终端切换到这个环境。

✅ **成功的标志**：`which python` 打印的路径以 `llm_deployment_workshop/.venv/bin/python` 结尾，版本为 `Python 3.12.x`。

### 3.4 安装依赖

🟩 运行位置：**Remote GPU server**

```bash
uv pip install "vllm==0.34.0" "openai==3.66.0" "huggingface_hub==2.6.0" --torch-backend=cu130
vllm download-kernels
```

这里沿用 vLLM 官方文档的安装方式：`uv pip install` 加 `--torch-backend`。`--torch-backend=cu130` 让 uv 安装 CUDA 13.0 版本的 PyTorch，也就是 vLLM 0.34.0 所对应的版本。官方文档用的是 `auto`；本教程显式指定这个值，是为了让每台机器装到的都是同一个版本。下载量有好几 GB。`vllm download-kernels` 会预先下载编译好的 GPU kernel，让第一次启动更快。

### 3.5 验证

🟩 运行位置：**Remote GPU server**

```bash
vllm --version
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

✅ **成功的标志**：第一条命令打印 `0.34.0`。第二条打印 `2.14.0+cu130 True`；`True` 表示 PyTorch 可以使用 GPU。

> [!TIP]
> 每次新建 tmux 会话或重新连接服务器后，都要重新激活这个环境：先执行 `cd ~/llm_deployment_workshop`，再执行 `source .venv/bin/activate`。后面的步骤在需要的地方会重复写出这两行。

<div align="right">

[← 第 2 步](#step-2) · [全部步骤](#steps) · [第 4 步 →](#step-4)

</div>

<a id="step-4"></a>

## 第 4 步：从 Hugging Face 下载模型权重

> 🎯 **目标**：在启动服务之前，先显式地把完整的模型下载到服务器磁盘上。

一个模型仓库包含三类文件：

- **权重**（`model-0000X-of-00005.safetensors`）：模型学到的参数。16.4 GB 几乎全是它。
- **Tokenizer**（`tokenizer.json`、`vocab.json`、`merges.txt`、`tokenizer_config.json`）：负责文本和 token 之间的相互转换，并包含 chat template。
- **配置**（`config.json`、`generation_config.json`）：模型结构和默认的采样参数。

这些文件保存在服务器磁盘的 `~/models/Qwen3-8B` 目录里。磁盘空间和 GPU 显存是两回事：下载只占用磁盘。到第 5 步 vLLM 加载权重时，才会占用 GPU 显存。

🟩 运行位置：**Remote GPU server**（位于 `~/llm_deployment_workshop`，环境已激活）

```bash
mkdir -p ~/models
hf download Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 --local-dir ~/models/Qwen3-8B
```

`--revision` 固定了模型仓库的确切版本，这样每个人下载到的文件完全一致。这个模型不需要登录 Hugging Face，也不需要 token；关于未认证请求的警告可以忽略。

检查下载结果。

🟩 运行位置：**Remote GPU server**

```bash
ls -lh ~/models/Qwen3-8B
du -sh ~/models/Qwen3-8B
ls ~/models/Qwen3-8B/*.safetensors | wc -l
head -n 1 ~/models/Qwen3-8B/.cache/huggingface/download/config.json.metadata
```

✅ **成功的标志**：

- `ls` 显示五个 `.safetensors` 文件，以及 tokenizer 和配置文件。
- `du` 显示约 `16G`。
- 文件计数为 `5`。
- 最后一条命令打印出实际下载的 revision：`b968826d9c46dd6066d109eabc6255188de91218`。

要确认下载是否完整，再执行一次同样的 `hf download` 命令。如果文件都齐了，它会很快结束，不会重新下载。如果之前下载被中断，同一条命令会接着下载。

<div align="right">

[← 第 3 步](#step-3) · [全部步骤](#steps) · [第 5 步 →](#step-5)

</div>

<a id="step-5"></a>

## 第 5 步：用 vLLM 启动模型服务

> 🎯 **目标**：在服务器上运行一个 OpenAI 兼容的 API，地址为 `http://127.0.0.1:8000/v1`，并由 API key 保护。

### 5.1 创建 API key（只做一次）

🟩 运行位置：**Remote GPU server**

```bash
openssl rand -hex 24 > ~/.vllm_api_key
chmod 600 ~/.vllm_api_key
```

这会把一个随机生成的 key 写进一个只有你的用户能读的文件。

> [!WARNING]
> 只执行一次。永远不要把这个 key 放进本仓库、文档或聊天消息里。

### 5.2 启动 vLLM

在 tmux 里启动 vLLM。tmux 让程序在后台持续运行，SSH 连接断开后也不会停止。

🟩 运行位置：**Remote GPU server**

```bash
tmux new -s vllm
```

现在你在一个名为 `vllm` 的 tmux 会话里。在其中启动 vLLM：

🟢 运行位置：**Additional remote terminal**（tmux 会话 `vllm`）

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

这条命令会一直运行并输出日志。离开这个会话但不停止 vLLM：按 <kbd>Ctrl</kbd>+<kbd>b</kbd>，松开，再按 <kbd>d</kbd>。这个操作叫 detach。

| 命令的组成部分 | 含义 |
|---|---|
| `~/models/Qwen3-8B` | 模型路径。因为是本地目录，vLLM 不会下载任何东西。 |
| `--served-model-name qwen3-8b` | 客户端在 `model` 字段里必须填写的名字。 |
| `--host 127.0.0.1` | 只监听回环地址。API 只能从服务器本机和通过 SSH tunnel 访问，不能从网络直接访问。 |
| `--port 8000` | API 的端口。 |
| `--dtype bfloat16` | 以 BF16 加载权重，也就是模型发布时的精度。 |
| `--max-model-len 8192` | 单个请求的最大上下文长度：prompt 加回答，单位是 token。模型最多支持 32,768；设小一些，每个请求需要的 KV cache 更少。 |
| `--gpu-memory-utilization 0.90` | vLLM 可使用的 GPU 显存比例上限，包括权重、工作内存和 KV cache。0.90 留出 10% 作为安全余量。这个值越低，留给 KV cache 的空间越少。vLLM 可能会打印一条警告，说有一部分空闲显存没有用于 KV cache；在这个设置下这是正常的。 |
| `--tensor-parallel-size 1` | 模型拆分到几块 GPU 上。`1` 表示单块 GPU。 |
| `--default-chat-template-kwargs '{"enable_thinking": false}'` | Qwen3 可以在回答之前先输出一段推理过程。这个参数默认把它关掉，回答更短、更直接。 |
| `--enable-auto-tool-choice` | 接受带工具的请求，由模型决定是否调用。Open WebUI（第 10 步）会在聊天请求里带上它的内置工具。 |
| `--tool-call-parser hermes` | vLLM 解读模型输出中工具调用的方式。`hermes` 是 Qwen3 所用格式对应的 parser。 |
| `VLLM_API_KEY` | API 认证。客户端对 `/v1/...` 的每个请求都必须带上这个 key。它通过环境变量传入，这样就不会出现在命令行里。 |

> [!WARNING]
> API key 只保护 `/v1` 下的路径。服务器的其他路径（例如 `/health`）不需要 key 就会响应。这正是 vLLM 要绑定到 `127.0.0.1` 的原因。不要把 8000 端口暴露到网络或公网上。

如果使用 30B–32B 模型，需要修改模型路径、对外的模型名，可能还要改 `--tensor-parallel-size`；见[改用 30B–32B 模型](#larger-model)。vLLM 默认会收集匿名的使用统计；如果要关闭，在 `vllm serve` 之前执行 `export VLLM_NO_USAGE_STATS=1`。

### 5.3 在模型加载时观察 GPU

🟩 运行位置：**Remote GPU server**

```bash
watch -n 1 nvidia-smi
```

vLLM 把权重从磁盘复制到 GPU 显存的过程中，`Memory-Usage` 会不断增长（Qwen3-8B 约 15 GiB）。之后，vLLM 会把剩余显存的大部分预留给 KV cache，直到 90% 的上限。只要 vLLM 在运行，这部分预留的显存就一直被占用，即使没有人发送请求。按 <kbd>Ctrl</kbd>+<kbd>C</kbd> 退出 `watch`。

### 5.4 如何知道 API 已就绪

加载需要几分钟。当第 6.1 步的 health check 返回 `200` 时，API 就绪。在此之前，`curl` 会报告无法连接。

- 服务器上的 API 地址：`http://127.0.0.1:8000/v1`
- 模型名：`qwen3-8b`

要查看 vLLM 的日志，attach 到它的会话：

🟩 运行位置：**Remote GPU server**

```bash
tmux attach -t vllm
```

再用 <kbd>Ctrl</kbd>+<kbd>b</kbd>、然后 <kbd>d</kbd> 来 detach。

> [!WARNING]
> 除非你确实想停止 vLLM，否则不要在这里按 <kbd>Ctrl</kbd>+<kbd>C</kbd>。

<div align="right">

[← 第 4 步](#step-4) · [全部步骤](#steps) · [第 6 步 →](#step-6)

</div>

<a id="step-6"></a>

## 第 6 步：用 curl 测试 API

> 🎯 **目标**：确认 API server 有响应，并且模型能生成文本。

在这个终端里设置 API key。第 5.2 步里的 `export` 只在 tmux 会话内有效。

🟩 运行位置：**Remote GPU server**

```bash
export VLLM_API_KEY="$(cat ~/.vllm_api_key)"
```

### 6.1 Health check

🟩 运行位置：**Remote GPU server**

```bash
curl -s -o /dev/null -w "%{http_code}\n" http://127.0.0.1:8000/health
```

✅ **成功的标志**：`200`。如果结果是 `000`，说明服务器还没有开始监听：等一会儿再试。这个路径不需要 API key。

### 6.2 列出模型

🟩 运行位置：**Remote GPU server**

```bash
curl -s http://127.0.0.1:8000/v1/models \
  -H "Authorization: Bearer $VLLM_API_KEY" | python3 -m json.tool
```

✅ **成功的标志**：返回一个 JSON 对象，它的 `data` 列表中有一项的 `"id"` 为 `"qwen3-8b"`。

### 6.3 Chat completion

🟩 运行位置：**Remote GPU server**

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

响应的结构如下（已简化；具体的值会不同）：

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
                "content": "<模型的回答>"
            },
            "finish_reason": "stop"
        }
    ],
    "usage": {
        "prompt_tokens": <数字>,
        "completion_tokens": <数字>,
        "total_tokens": <数字>
    }
}
```

回答在 `choices[0].message.content` 里。`finish_reason` 为 `stop` 表示模型自己结束了回答，为 `length` 表示达到了 `max_tokens`。`usage` 统计了 prompt 和回答各用了多少 token。

**API server 和模型是两层。** API server 是一个 HTTP 程序：它接收请求、检查 API key、把 `messages` 转成 prompt，并调度任务。模型是 GPU 显存里的那组权重，负责生成 token。第 6.1 和 6.2 步只测试 API server；第 6.3 步同时测试两者。401（key 错误）或 404（模型名错误）这类错误由 API server 直接返回，不会用到模型。

<div align="right">

[← 第 5 步](#step-5) · [全部步骤](#steps) · [第 7 步 →](#step-7)

</div>

<a id="step-7"></a>

## 第 7 步：用 Python 调用模型

> 🎯 **目标**：用官方的 OpenAI SDK，在 Python 脚本里调用模型。

脚本是 [`examples/inference.py`](examples/inference.py)。它从环境变量读取三个设置：

| 变量 | 默认值 | 含义 |
|---|---|---|
| `VLLM_BASE_URL` | `http://127.0.0.1:8000/v1` | API 的地址，包含 `/v1`。 |
| `VLLM_API_KEY` | 无（必填） | API key。从环境变量读取，这样它永远不会出现在代码里。 |
| `VLLM_MODEL` | `qwen3-8b` | 对外的模型名。 |

请求中的几个参数：

- `messages` 是到目前为止的对话：一个消息列表，每条消息有 `role`（`system`、`user` 或 `assistant`）和 `content`。
- `temperature` 控制随机性：值越低，回答越稳定；值越高，回答越多样。
- `max_tokens` 是回答长度的上限，单位是 token。

🟩 运行位置：**Remote GPU server**

```bash
cd ~/llm_deployment_workshop
source .venv/bin/activate
export VLLM_API_KEY="$(cat ~/.vllm_api_key)"
python examples/inference.py
```

✅ **成功的标志**：脚本打印出模型的回答，后面跟着一行，形如 `[model: qwen3-8b | prompt tokens: ... | generated tokens: ...]`。

同一个脚本不用修改，也可以在本地电脑上运行，只要本地有一条连到服务器的 SSH tunnel。第 8 步会演示。

<div align="right">

[← 第 6 步](#step-6) · [全部步骤](#steps) · [第 8 步 →](#step-8)

</div>

<a id="step-8"></a>

## 第 8 步：访问其他研究者部署的模型

> 🎯 **目标**：通过安全的连接，从你自己的电脑调用共享的模型。

> [!NOTE]
> **这一步是独立的。** 它面向只想使用管理员已部署模型的研究者。你**不需要** GPU、CUDA、vLLM 或模型权重，并且可以跳过第 1–7 步。研究者的所有命令都在自己的电脑上执行。

向管理员索取：

1. 服务器地址和 SSH 用户名。
2. 对你的 SSH key 的授权（8.1 和 8.2）。
3. API key，通过你所在机构认可的、可用于传递密钥的渠道发送。
4. 对外的模型名（本教程中是 `qwen3-8b`）。

本 workshop 默认的连接方式是 SSH 端口转发。如果你无法获得服务器的 SSH 访问权限，不要要求开放 8000 端口。请向管理员索取机构认可的共享端点，例如位于内部网络中或带认证的 HTTPS 端点，并把它的地址用作 `VLLM_BASE_URL`。未经认证的 vLLM API 绝不能暴露在公网上。

如果你就是管理员，跳过 8.1–8.4：你在第 1 步建立的 SSH 连接已经转发了 8000 端口。8.5 和 8.6 在你自己电脑的终端里执行。

### 8.1 研究者：创建 SSH key

🟦 运行位置：**Local computer**

```bash
ssh-keygen -t ed25519 -f ~/.ssh/llm_workshop -C "llm-workshop"
cat ~/.ssh/llm_workshop.pub
```

`ssh-keygen` 会询问是否设置 passphrase（可选）。最后一条命令会打印你的**公钥**，只有一行。把这一行发给管理员。绝不要发送 `~/.ssh/llm_workshop` 这个文件，它是你的私钥。

### 8.2 管理员：授权这个 key 仅用于 tunnel

先单独执行第一行。然后粘贴研究者的公钥，再按 <kbd>Enter</kbd>。

🟩 运行位置：**Remote GPU server**

```bash
read -r RESEARCHER_PUBKEY
```

🟩 运行位置：**Remote GPU server**

```bash
echo "command=\"/bin/false\",restrict,port-forwarding,permitopen=\"127.0.0.1:8000\" $RESEARCHER_PUBKEY" >> ~/.ssh/authorized_keys
tail -n 1 ~/.ssh/authorized_keys
```

✅ **成功的标志**：文件的最后一行以 `command=` 开头，以研究者的 key 结尾。

key 前面的选项限制了它的用途：不能打开 shell，不能执行命令，只能把端口转发到 `127.0.0.1:8000`，也就是 vLLM API。这是标准的 OpenSSH 功能，与 RONIN 或 AWS 无关。是否允许用这种方式让研究者访问这台机器，以及研究者所在的网络能否连到 SSH（22 端口），取决于你所在的机构；请向 RONIN 或 AWS 管理员确认。

### 8.3 研究者：保存连接配置

把地址换成管理员给你的地址。

🟦 运行位置：**Local computer**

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

### 8.4 研究者：打开 SSH tunnel

🔵 运行位置：**Additional local terminal**（必须一直开着）

```bash
ssh -N -L 8000:127.0.0.1:8000 llm-gpu
```

这条命令不输出任何内容，也不会返回。这是正常的：只要它在运行，你电脑上的 8000 端口就连着服务器上的 8000 端口。`-N` 表示“不执行远程命令”，`-L 8000:127.0.0.1:8000` 表示“把我本地的 8000 端口转发到服务器眼中的 `127.0.0.1:8000`”。用完后按 <kbd>Ctrl</kbd>+<kbd>C</kbd> 关闭 tunnel。

### 8.5 研究者：用 curl 测试

执行这一行，然后粘贴 API key 并按 <kbd>Enter</kbd>。粘贴时屏幕上不会显示任何内容。

🟦 运行位置：**Local computer**

```bash
read -s VLLM_API_KEY && export VLLM_API_KEY
```

🟦 运行位置：**Local computer**

```bash
curl -s http://127.0.0.1:8000/v1/models -H "Authorization: Bearer $VLLM_API_KEY"
```

✅ **成功的标志**：返回的 JSON 文本中包含模型名 `qwen3-8b`。

### 8.6 研究者：运行 Python 示例

留在 8.5 的那个终端里，因为 `VLLM_API_KEY` 已在其中设置。下面的命令会创建一个很小的本地环境，里面只有 OpenAI SDK。

🟦 运行位置：**Local computer**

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

✅ **成功的标志**：打印出模型的回答，和第 7 步一样。如果管理员使用了不同的模型名，先执行 `export VLLM_MODEL="<那个名字>"`。

<div align="right">

[← 第 7 步](#step-7) · [全部步骤](#steps) · [第 9 步 →](#step-9)

</div>

<a id="step-9"></a>

## 第 9 步：同时服务多位研究者

> 🎯 **目标**：看到一个正在运行的模型可以同时处理多个请求。

原理：

- **共享 GPU。** 只有一个 vLLM 进程，GPU 显存里只有一份权重。所有研究者都把请求发给它，没有人需要各自加载模型。
- **Continuous batching。** vLLM 不会等一个请求处理完再开始下一个。在每一步生成中，它把所有活跃请求的下一个 token 放在一次 GPU 计算里一起处理；新请求一到达就可以加入。
- **KV cache。** 每个活跃请求占用的 KV cache 与它上下文中的 token 数成正比。这块 cache 是共用的：满了之后，新请求要等其他请求结束。

影响容量的因素：

| 如果增大… | 影响 |
|---|---|
| 模型大小 | 权重占用更多 GPU 显存，留给 KV cache 的更少，每个 token 的生成也更慢。 |
| 上下文长度（`--max-model-len`、很长的对话） | 每个请求占用更多 KV cache，因此能同时容纳的请求更少。 |
| 同时进行的请求数 | 总吞吐量更高，但每个请求变慢；KV cache 满了之后，请求开始排队。 |

一台服务器能支持多少位研究者，取决于模型、GPU 以及他们的使用方式。请用你们自己的实际负载来测量。

**演示。** vLLM 必须正在运行（第 5 步）。

🟩 运行位置：**Remote GPU server**（已设置 `VLLM_API_KEY`）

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

`&` 把每个请求放到后台执行，所以三个请求是同时进行的。`wait` 会在全部完成后返回。这期间 shell 会打印类似 `[1] 12345` 的作业编号，这是正常的。打印三个回答：

🟩 运行位置：**Remote GPU server**

```bash
for i in 1 2 3; do
  python3 -c "import json, sys; print(json.load(open(sys.argv[1]))['choices'][0]['message']['content'])" /tmp/response_$i.json
  echo "-----"
done
```

✅ **成功的标志**：得到三个回答。

vLLM 的日志记录了它们是如何被处理的：

🟩 运行位置：**Remote GPU server**

```bash
tmux attach -t vllm
```

日志每隔一段时间会打印一行状态。当它正好统计到三个请求都在进行时，其中会有 `Running: 3 reqs`。用 <kbd>Ctrl</kbd>+<kbd>b</kbd>、然后 <kbd>d</kbd> 来 detach。再执行 `nvidia-smi`：`Memory-Usage` 与第 5.3 步时相同，因为三个请求共用已经加载好的同一个模型。

<div align="right">

[← 第 8 步](#step-8) · [全部步骤](#steps) · [第 10 步 →](#step-10)

</div>

<a id="step-10"></a>

## 第 10 步：安装并配置 Open WebUI

> 🎯 **目标**：在服务器上运行一个使用 vLLM API 的浏览器聊天界面，包括一个管理员账号、若干研究者账号，并让他们能使用 Qwen 模型。

Open WebUI 用它的官方 Python 包安装，放在单独的 uv 环境里。之所以必须用单独的环境，是因为 Open WebUI 和 vLLM 需要同一批库的不同版本。

前提：vLLM 正在运行（第 5 步）。

### 10.1 安装

🟩 运行位置：**Remote GPU server**

```bash
mkdir -p ~/open-webui
cd ~/open-webui
uv venv --python 3.12 --seed --managed-python
source .venv/bin/activate
which python
uv pip install "open-webui==0.13.5" --torch-backend=cpu
```

`source .venv/bin/activate` 把这个终端从 vLLM 的环境切换到 Open WebUI 的环境；此时 `which python` 打印的路径必须以 `open-webui/.venv/bin/python` 结尾。`--torch-backend=cpu` 安装 CPU 版本的 PyTorch：Open WebUI 只在一些小的辅助模型上用到 PyTorch，GPU 留给 vLLM 专用。

### 10.2 启动

Open WebUI 运行在它自己的 tmux 会话里。

🟩 运行位置：**Remote GPU server**

```bash
tmux new -s webui
```

🟢 运行位置：**Additional remote terminal**（tmux 会话 `webui`）

```bash
cd ~/open-webui
source .venv/bin/activate
export DATA_DIR="$HOME/open-webui/data"
export OPENAI_API_BASE_URL="http://127.0.0.1:8000/v1"
export OPENAI_API_KEY="$(cat ~/.vllm_api_key)"
export ENABLE_OLLAMA_API=false
open-webui serve --host 127.0.0.1 --port 8080
```

这条命令会一直运行。用 <kbd>Ctrl</kbd>+<kbd>b</kbd>、然后 <kbd>d</kbd> 来 detach。

| 设置 | 含义 |
|---|---|
| `DATA_DIR` | 持久化数据：账号、对话和设置都保存在 `~/open-webui/data`。 |
| `OPENAI_API_BASE_URL` | vLLM API 的端点。两个服务在同一台服务器上，所以地址是 `127.0.0.1`。 |
| `OPENAI_API_KEY` | vLLM 的 API key，从 key 文件读取。Open WebUI 向 vLLM 发送的每个请求都会带上它。 |
| `ENABLE_OLLAMA_API=false` | 关闭用不到的 Ollama 连接。 |
| `--host 127.0.0.1 --port 8080` | 只监听回环地址的 8080 端口。 |

> [!NOTE]
> - 始终从 `~/open-webui` 目录启动 Open WebUI。它会在启动时所在的目录写入一个 `.webui_secret_key` 文件，之后每次启动都需要同一个文件。
> - 第一次启动需要一到两分钟。它会从 Hugging Face 下载一个小的辅助模型；这不是 Qwen 模型。
> - 连接设置只在第一次启动时从环境变量读取，然后保存到数据库。以后要修改，请在浏览器里用管理员设置修改（10.4）。
> - 关于 `ffmpeg` 的警告可以忽略；它只影响音频功能。

### 10.3 在浏览器中打开

🟩 运行位置：**Remote GPU server**

```bash
curl -s http://127.0.0.1:8080/health
```

✅ **成功的标志**：`{"status":true}`。如果连接失败，说明 Open WebUI 还在启动：等一会儿再试。

然后在你电脑的浏览器中打开 `http://localhost:8080`。Open WebUI 只在服务器本机监听，你的 SSH 连接把 8080 端口转发给它（第 1.4 步）。

### 10.4 创建管理员账号并检查配置

下面的界面名称来自 Open WebUI 0.13.5 的英文界面，括号里是简体中文界面中对应的名称。界面语言会跟随浏览器的语言。

1. 点击 **Get started**（开始使用）。填写名称、邮箱地址和密码，然后点击 **Create Admin Account**（创建管理员账号）。第一个账号会成为管理员。它创建之后，公开注册会自动关闭。邮箱地址就是登录名。请设置一个强密码，不要重复使用其他地方的密码。
2. 点击 **Okay, Let's Go!**（确认，开始使用！）关闭 “What's New” 窗口。
3. 聊天输入框里的模型选择器已经显示 `qwen3-8b`。输入 `Explain the SIR epidemic model in simple terms.` 并按 <kbd>Enter</kbd>。 ✅ **成功的标志**：回答逐字出现。
4. 检查连接：点击左下角的用户图标 → **Admin Panel**（管理员面板）→ **Settings**（设置）→ **Connections**（外部连接）。在 “Manage OpenAI API Connections” 下可以看到 `http://127.0.0.1:8000/v1`，并且 “Ollama API” 处于关闭状态。这个设置页面也可以直接通过 `http://localhost:8080/admin/settings` 打开。
5. 检查注册设置：在同一个设置页面打开 **Authentication**（身份验证）。**New Sign Ups**（新注册用户）处于关闭状态，**Default User Role**（默认用户角色）为 `pending`（待激活）。
6. 建议：在同一个设置页面打开 “Admin”（管理员）分组下的 **General**（通用），关闭 **Community Sharing**，然后点击 **Save**（保存）。这样对话就不能被分享到公开的 Open WebUI 社区网站。

### 10.5 让研究者可以使用

1. 开放模型：**Admin Panel**（管理员面板）→ **Settings**（设置）→ **Models**（模型）。在 `qwen3-8b` 这一行，打开 **⋯** 菜单，点击 **Make Public**（设为公开）。模型旁边的标记会从 `Private` 变成 `Public`。在这之前，只有管理员能看到这个模型。
2. 为每位研究者创建一个账号：**Admin Panel**（管理员面板）→ **Users**（用户）→ **Add User**（添加用户）。角色保持 **User**（用户），填写名称、邮箱地址和初始密码，然后点击 **Save**（保存）。
3. 通过你所在机构认可的渠道，把登录信息分别发给每位研究者，并请他们在首次登录后修改密码（用户图标 → **Settings**（设置）→ **Account**（账号））。

不要创建多人共用的账号，也不要给研究者管理员角色。

<div align="right">

[← 第 9 步](#step-9) · [全部步骤](#steps) · [第 11 步 →](#step-11)

</div>

<a id="step-11"></a>

## 第 11 步：把 Open WebUI 分享给其他研究者

> 🎯 **目标**：获得授权的研究者从各自的电脑使用同一个 Open WebUI，每人使用自己的账号。

分享有两种方式：

- **本 workshop 的做法：每位研究者一条 SSH tunnel。** 不向网络开放任何端口。下面讲的就是这种方式。
- **长期使用：机构认可的方案**，例如内部网络（VPN），或由 IT 部门运维的带认证的 HTTPS 端点。这超出了本教程的范围。不要自己在防火墙或 security group 里开放 8080 或 8000 端口。

前提：vLLM（第 5 步）和 Open WebUI（第 10 步）正在运行，并且研究者已经有账号（10.5）。

### 11.1 研究者：创建 SSH key

🟦 运行位置：**Local computer**

```bash
ssh-keygen -t ed25519 -f ~/.ssh/llm_workshop -C "llm-workshop"
cat ~/.ssh/llm_workshop.pub
```

把打印出的那一行（公钥）发给管理员。如果已经在 8.1 做过，跳过这一步。

### 11.2 管理员：授权这个 key 仅用于 Open WebUI

先单独执行第一行。然后粘贴研究者的公钥，再按 <kbd>Enter</kbd>。

🟩 运行位置：**Remote GPU server**

```bash
read -r RESEARCHER_PUBKEY
```

🟩 运行位置：**Remote GPU server**

```bash
echo "command=\"/bin/false\",restrict,port-forwarding,permitopen=\"127.0.0.1:8080\" $RESEARCHER_PUBKEY" >> ~/.ssh/authorized_keys
tail -n 1 ~/.ssh/authorized_keys
```

✅ **成功的标志**：文件的最后一行以 `command=` 开头，以研究者的 key 结尾。

这个 key 只能把端口转发到 8080 上的 Open WebUI。它不能打开 shell，也到不了 8000 端口上的 vLLM API。如果某位研究者既要用网页界面又要用 API（第 8 步），请只写一行并同时包含两个权限，而不是写两行：`permitopen="127.0.0.1:8080",permitopen="127.0.0.1:8000"`。以后要取消访问权限，从 `~/.ssh/authorized_keys` 中删掉这位研究者的那一行即可。

### 11.3 研究者：保存连接配置

把地址换成管理员给你的地址。如果已经在 8.3 做过，跳过这一步。

🟦 运行位置：**Local computer**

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

### 11.4 研究者：打开 tunnel 并登录

🔵 运行位置：**Additional local terminal**（必须一直开着）

```bash
ssh -N -L 8080:127.0.0.1:8080 llm-gpu
```

在浏览器中打开 `http://localhost:8080`。用你自己账号的邮箱地址和密码登录，选择 `qwen3-8b`，然后发送一条消息。

### 11.5 两位研究者同时使用

研究者 A 和研究者 B 各自在自己的电脑上完成 11.1–11.4，并用各自的账号登录。两人同时与同一个模型对话，每个人只能看到自己的对话历史。

如果想一个人演练，可以在普通浏览器窗口里以研究者 A 登录，在无痕窗口里以研究者 B 登录。

### 11.6 分享之前要检查的事项

- **独立账号。** 一人一个账号。对话属于创建它的账号。
- **对话。** 研究者之间看不到彼此的对话。但管理员默认可以打开所有用户的对话；请告知你的研究者。如果要关闭这一点，在 `open-webui serve` 之前执行 `export ENABLE_ADMIN_CHAT_ACCESS=false`。
- **注册。** 保持新用户注册关闭（10.4）。只由管理员创建账号。
- **后端 API。** 只使用浏览器的研究者只获得 8080 端口的访问权限，也不需要 vLLM 的 API key。
- **凭据。** 不要把密码、API key 或私钥写进文档、聊天消息、代码或本仓库。

请向 RONIN 或 AWS 管理员确认：

- 研究者所用的网络能否连到 SSH（22 端口），或者是否必须使用 VPN。
- 是否允许把研究者的 SSH key 添加到这台机器上；如果不允许，机构要求使用哪种访问方式。
- 是否必须使用内部网络或带认证的 HTTPS 端点，而不是 SSH tunnel。
- 这台服务器上允许处理哪些类型的数据。

<div align="right">

[← 第 10 步](#step-10) · [全部步骤](#steps) · [第 12 步 →](#step-12)

</div>

<a id="step-12"></a>

## 第 12 步：管理和停止部署

> 🎯 **目标**：让服务在没有打开终端的情况下继续运行，检查它们的状态，停止它们，并停止为 GPU 付费。

有三种操作很容易混淆：

| 操作 | 结果 |
|---|---|
| 关闭终端或 SSH 连接断开 | vLLM 和 Open WebUI 继续运行，因为它们运行在 tmux 里。服务器继续运行，也继续计费。 |
| 停止进程（<kbd>Ctrl</kbd>+<kbd>C</kbd>） | 对应的服务停止，并释放它占用的 GPU 显存。模型文件、Python 环境和 Open WebUI 的数据仍然留在磁盘上。服务器继续运行。 |
| 停止云实例 | 所有进程结束，GPU 机器停止计费。磁盘以及上面的所有内容都会保留，存储仍然收费。 |

### 12.1 断开、重新连接并检查状态

先关掉浏览器里的 Open WebUI 标签页：只有当转发的端口不再被使用时，SSH 连接才会结束。然后离开服务器。两个服务会继续运行。

🟩 运行位置：**Remote GPU server**

```bash
exit
```

之后重新连接并检查：

🟦 运行位置：**Local computer**

```bash
ssh llm-gpu
```

🟩 运行位置：**Remote GPU server**

```bash
tmux ls
curl -s -o /dev/null -w "%{http_code}\n" http://127.0.0.1:8000/health
curl -s http://127.0.0.1:8080/health
nvidia-smi
```

✅ **成功的标志**：`tmux ls` 列出 `vllm` 和 `webui` 两个会话；第一条 `curl` 打印 `200`；第二条打印 `{"status":true}`；`nvidia-smi` 显示 GPU 显存已被占用，并列出 vLLM 进程。

### 12.2 停止服务

先停 Open WebUI，再停 vLLM。对每个服务：attach，按 <kbd>Ctrl</kbd>+<kbd>C</kbd>，等待提示符出现，然后输入 `exit` 关闭会话。

🟩 运行位置：**Remote GPU server**

```bash
tmux attach -t webui
```

🟩 运行位置：**Remote GPU server**

```bash
tmux attach -t vllm
```

检查 GPU 显存是否已经释放：

🟩 运行位置：**Remote GPU server**

```bash
nvidia-smi --query-gpu=memory.used --format=csv
```

✅ **成功的标志**：数值接近 0 MiB。

### 12.3 再次启动服务

再次启动 vLLM 不会下载任何东西：权重直接从 `~/models/Qwen3-8B` 加载。

🟩 运行位置：**Remote GPU server**

```bash
tmux new -s vllm
```

🟢 运行位置：**Additional remote terminal**（tmux 会话 `vllm`）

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

用 <kbd>Ctrl</kbd>+<kbd>b</kbd>、然后 <kbd>d</kbd> 来 detach。然后启动 Open WebUI：

🟩 运行位置：**Remote GPU server**

```bash
tmux new -s webui
```

🟢 运行位置：**Additional remote terminal**（tmux 会话 `webui`）

```bash
cd ~/open-webui
source .venv/bin/activate
export DATA_DIR="$HOME/open-webui/data"
export OPENAI_API_BASE_URL="http://127.0.0.1:8000/v1"
export OPENAI_API_KEY="$(cat ~/.vllm_api_key)"
export ENABLE_OLLAMA_API=false
open-webui serve --host 127.0.0.1 --port 8080
```

再次用 <kbd>Ctrl</kbd>+<kbd>b</kbd>、然后 <kbd>d</kbd> 来 detach。Open WebUI 启动后，之前保存的账号、对话和设置都还在。

### 12.4 停止云实例

停止服务并不会停止计费。当天用完后，请停止机器：

- **RONIN：** 在 Machine Summary 页面使用这台机器的停止按钮。RONIN 也可以按计划自动停止机器（Smart Schedule）。
- **AWS EC2：** 选中实例，然后选择 **Instance state** → **Stop instance**。

停止之后：

- 你不再为 GPU 机器付费，但在删除之前，仍然要为挂载在它上面的存储付费。
- 模型文件、两个 Python 环境和 Open WebUI 的数据都会保留。再次启动机器后，重复 12.3 即可，不需要重新下载或安装任何东西。
- 在 AWS 上，实例重新启动后公网地址通常会改变。请更新你电脑上 `~/.ssh/config` 里的 `HostName`。

> [!CAUTION]
> **Terminate** 实例（AWS）或 **delete** 机器（RONIN）与停止不同：它会删除磁盘，包括模型和 Open WebUI 的全部数据。

<div align="right">

[← 第 11 步](#step-11) · [全部步骤](#steps) · [第 13 步 →](#step-13)

</div>

<a id="step-13"></a>

## 第 13 步：故障排查

| 服务器上的问题 | 连接与调用 |
|---|---|
| [13.1 检测不到 GPU](#ts-1) | [13.7 API 连接被拒绝](#ts-7) |
| [13.2 NVIDIA 驱动或 CUDA 不兼容](#ts-2) | [13.8 模型名不正确](#ts-8) |
| [13.3 Python 依赖安装失败](#ts-3) | [13.9 API 认证失败](#ts-9) |
| [13.4 模型下载失败](#ts-4) | [13.10 Open WebUI 连接不上 vLLM](#ts-10) |
| [13.5 磁盘空间不足](#ts-5) | [13.11 SSH tunnel 与端口冲突](#ts-11) |
| [13.6 CUDA out-of-memory（显存不足）](#ts-6) |  |

<a id="ts-1"></a>

### 13.1 检测不到 GPU

找不到 `nvidia-smi`，或者它报告无法与 NVIDIA 驱动通信。原因是机器没有 GPU，或者镜像里没有 NVIDIA 驱动。

🟩 运行位置：**Remote GPU server**

```bash
lspci | grep -i nvidia
nvidia-smi
```

- `lspci` 没有输出：这个机器类型没有 GPU。用带 GPU 的类型重新创建机器（第 1 步）。
- `lspci` 列出了 NVIDIA 设备，但 `nvidia-smi` 失败：驱动缺失或没有加载。先试试 `sudo reboot`。如果没有用，用带 NVIDIA 驱动的镜像重新创建机器（第 1 步）；这比手动安装驱动更快。

<a id="ts-2"></a>

### 13.2 NVIDIA 驱动或 CUDA 不兼容

`torch.cuda.is_available()` 打印 `False`，或者 vLLM 启动时因为 CUDA 或驱动错误而退出。常见原因是驱动版本低于 580，无法运行 CUDA 13.0 版本的 PyTorch。

🟩 运行位置：**Remote GPU server**（位于 `~/llm_deployment_workshop`，环境已激活）

```bash
nvidia-smi --query-gpu=driver_version --format=csv,noheader
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

- 驱动版本低于 580：用最新的 Deep Learning 镜像重新创建机器，或请管理员升级驱动。不要安装 CUDA toolkit；它不是必需的，也解决不了这个问题。
- PyTorch 版本不是以 `+cu130` 结尾：重新执行第 3.4 步的 `uv pip install` 命令。

<a id="ts-3"></a>

### 13.3 Python 依赖安装失败

常见原因：环境没有激活、有其他 Python 工具干扰、磁盘已满，或者下载被中断。

🟩 运行位置：**Remote GPU server**

```bash
cd ~/llm_deployment_workshop
which python
python --version
df -h ~
```

`which python` 必须指向 `llm_deployment_workshop/.venv` 里面，版本必须是 3.12。如果提示符里有 `(base)`，说明 Conda 处于激活状态：先执行 `conda deactivate`。如果想从头再来，删除环境并重做第 3.3 和 3.4 步：

🟩 运行位置：**Remote GPU server**

```bash
cd ~/llm_deployment_workshop
rm -rf .venv
```

<a id="ts-4"></a>

### 13.4 模型下载失败

下载中途停止，或报告连接错误。原因通常是网络问题，或者服务器不被允许访问 `huggingface.co`。

🟩 运行位置：**Remote GPU server**

```bash
curl -sI https://huggingface.co | head -n 1
df -h ~
```

- 第一条命令打印出一行 HTTP 状态：说明网站可以访问。重新执行第 4 步的 `hf download` 命令；它会从中断的地方继续。
- 没有任何响应：出站的互联网访问被拦截了。请联系管理员。
- 磁盘已满：见 13.5。

<a id="ts-5"></a>

### 13.5 磁盘空间不足

错误信息中包含 `No space left on device`。

🟩 运行位置：**Remote GPU server**

```bash
df -h ~
du -sh ~/models ~/.cache
```

用 `uv cache clean` 释放空间，或者用 `rm -rf ~/models/Qwen3-8B` 删除不完整的模型目录后重新下载。如果磁盘本身就太小，请在 RONIN 或 AWS 控制台里扩大卷（可能需要管理员协助），重启服务器，然后再用 `df -h ~` 检查。

<a id="ts-6"></a>

### 13.6 CUDA out-of-memory（显存不足）

vLLM 在加载过程中因 out-of-memory 错误而退出。原因可能是 GPU 对这个模型来说太小、有其他程序在占用 GPU 显存，或者上下文长度相对于剩余显存来说太大。

🟩 运行位置：**Remote GPU server**

```bash
nvidia-smi
```

- 表格底部列出了其他进程：把它停掉。如果是之前没有退出的 vLLM，可以用 `pkill -f "vllm serve"` 停止。
- 否则，减少 vLLM 需要的 KV cache：把 `--max-model-len 8192` 改成 `--max-model-len 4096`。
- 如果模型比 GPU 显存还大，就需要更大的 GPU、多块 GPU，或者量化版本（见[模型与硬件](#model)）。

<a id="ts-7"></a>

### 13.7 API 连接被拒绝

`curl` 报告无法连接到 8000 端口。说明这个端口上没有程序在监听：vLLM 没有启动、还在加载模型，或者已经因错误退出。

🟩 运行位置：**Remote GPU server**

```bash
ss -ltn | grep -E ':8000|:8080'
tmux ls
```

- 没有 `:8000` 这一行：用 `tmux attach -t vllm` 查看 vLLM 的日志。如果还在加载，就等待。如果显示了错误，先解决它，再重新启动 vLLM。如果 `tmux ls` 没有列出名为 `vllm` 的会话，就启动 vLLM（第 12.3 步）。
- 在本地电脑上出现同样的错误，说明 SSH tunnel 没有在运行（见 13.11）。

<a id="ts-8"></a>

### 13.8 模型名不正确

API 返回 HTTP 404，并提示模型不存在。`model` 字段必须与对外的模型名完全一致，不能是 Hugging Face 的模型 ID，也不能是目录路径。

🟩 运行位置：**Remote GPU server**（已设置 `VLLM_API_KEY`）

```bash
curl -s http://127.0.0.1:8000/v1/models \
  -H "Authorization: Bearer $VLLM_API_KEY" | python3 -m json.tool
```

在请求中使用 `id` 的值（`qwen3-8b`）；运行 Python 示例时，把 `VLLM_MODEL` 设置为这个值。

<a id="ts-9"></a>

### 13.9 API 认证失败

API 返回 HTTP 401。说明没有带 key，或者 key 与启动 vLLM 时使用的不一致。环境变量不会在不同终端之间共享。

🟩 运行位置：**Remote GPU server**

```bash
echo ${#VLLM_API_KEY}
```

这条命令只打印 key 的长度，不会显示 key 本身。预期的值是 `48`。如果打印 `0`，就设置这个变量：在服务器上用 `export VLLM_API_KEY="$(cat ~/.vllm_api_key)"`，在研究者的电脑上用第 8.5 步的命令。如果你重新生成了 key，需要重启 vLLM，并在 Open WebUI 的连接设置里填入新的 key（13.10）。

<a id="ts-10"></a>

### 13.10 Open WebUI 连接不上 vLLM

模型选择器是空的，或者发送消息后返回连接错误。先在服务器上直接测试 vLLM：

🟩 运行位置：**Remote GPU server**

```bash
curl -s http://127.0.0.1:8000/v1/models \
  -H "Authorization: Bearer $(cat ~/.vllm_api_key)" | python3 -m json.tool
```

- 这条命令失败：问题出在 vLLM。见 13.7 和 13.9。
- 这条命令成功，但 Open WebUI 里没有模型：打开 **Admin Panel**（管理员面板）→ **Settings**（设置）→ **Connections**（外部连接），点击该连接旁边的齿轮图标。URL 必须是 `http://127.0.0.1:8000/v1`（包含 `/v1`），key 必须是 `~/.vllm_api_key` 文件的内容。第一次启动之后，再修改环境变量是不起作用的；请在这里修改。
- 管理员能看到模型，但研究者看不到：把模型设为公开（第 10.5 步）。

<a id="ts-11"></a>

### 13.11 SSH tunnel 与端口冲突

| 提示信息 | 含义 | 解决办法 |
|---|---|---|
| 连接服务器或启动 tunnel 时出现 `Address already in use` | 你电脑上的另一个程序（常常是之前没关的 SSH 连接）已经占用了这个本地端口。 | 关掉旧的连接，或者换一个本地端口（见下文）。 |
| SSH 终端里出现 `open failed: connect failed: Connection refused`，同时浏览器或 `curl` 提示连接被重置 | 服务器上的服务没有在运行。 | 请管理员按第 12.1 步检查。 |
| tunnel 的终端里出现 `open failed: administratively prohibited` | 你的 SSH key 没有被允许转发到这个端口。 | 联系管理员（第 8.2 和 11.2 步）。 |
| `Permission denied (publickey)` | 服务器不认识你的 key，或者 SSH 用了另一个 key。 | 检查 `~/.ssh/config` 里的 `IdentityFile`；请管理员添加你的公钥。 |
| 连接超时 | 从你的网络连不到服务器的 22 端口。 | 向管理员询问网络或 VPN 方面的要求。 |

查看本地端口被谁占用：

🟦 运行位置：**Local computer**

```bash
lsof -nP -iTCP:8000 -sTCP:LISTEN
lsof -nP -iTCP:8080 -sTCP:LISTEN
```

如果 8000 或 8080 已被占用，可以改用其他本地端口。第一个冒号前面的数字是你电脑上的端口：

🔵 运行位置：**Additional local terminal**（必须一直开着）

```bash
ssh -N -L 18000:127.0.0.1:8000 -L 18080:127.0.0.1:8080 llm-gpu
```

然后在浏览器中打开 `http://localhost:18080`；运行 Python 示例前，先执行 `export VLLM_BASE_URL="http://127.0.0.1:18000/v1"`。

管理员则在 `~/.ssh/config` 里换本地端口：把两行 `LocalForward` 的第一个数字换掉，例如 `LocalForward 18080 127.0.0.1:8080`，然后重新连接。

<div align="right">

[← 第 12 步](#step-12) · [全部步骤](#steps) · [回到顶部 ↑](#readme-top)

</div>

---

<a id="validation"></a>

## 验证状态

> [!IMPORTANT]
> 本教程把“实际执行过”的内容和“仅对照官方文档核对过”的内容分开列出。**完整流程尚未在 GPU 服务器上跑通过。**

已在一台没有 GPU 的本地电脑上执行（macOS，2026 年 12 月 8 日）：

- `examples/inference.py`：使用 OpenAI SDK 3.66.0 和 Python 3.12，对接本地模拟的 OpenAI 兼容 API（成功、缺少 key、key 错误、模型名错误四种情况）。
- 第 6 步和第 9 步的 `curl` 请求以及并发循环：对接同一个模拟 API，而不是 vLLM。
- uv 0.13.13：`uv venv`、`uv pip install "openai==3.66.0"`，以及第 3.4 步和第 10.1 步两条安装命令在 Linux x86_64、Python 3.12 下的依赖解析。
- 带固定 revision 的 `hf download`：对完整模型做了 dry run，并实际下载了其中较小的配置文件。
- Open WebUI 0.13.5：用 uv 安装，并连接到模拟 API。验证了通过环境变量建立连接、创建第一个管理员账号、注册自动关闭、**Add User**、**Make Public**、两个账号的对话历史相互隔离，以及重启后数据仍然保留。第 10 步和第 11 步中的界面名称来自这次运行。
- 第 8 步和第 11 步中受限 SSH key 的选项以及 `ssh -N -L` tunnel：对接本地的测试 SSH 服务器。

已通过 SSH 在一台 RONIN 机器上执行（Ubuntu 22.04，2026 年 12 月 8 日），没有启动 vLLM 或 Open WebUI：

- 第 1.4 步的 SSH 别名：一条连接在服务器上执行命令的同时，把本地端口转发到服务器上只监听 `127.0.0.1` 的服务。
- 第 5、10、12 步中用到的 tmux：SSH 连接关闭后会话继续运行；在会话内 `export` 的变量在会话外不存在。

仅对照官方文档和源代码核对过，仍需在 GPU 服务器上确认：

- 第 1 步（RONIN 和 AWS 控制台）以及第 2 步的输出。
- 第 3.4 和 3.5 步：在 Linux 上安装带 CUDA 13.0 的 vLLM 0.34.0，以及 `vllm download-kernels`。
- 第 4 步：完整的 16.4 GB 下载。
- 第 5 步：`vllm serve` 及其所有参数、加载时间和显存占用。
- 第 6、7、9 步对接真实的 vLLM 服务，以及第 10 步中 Open WebUI 连接到 vLLM。
- 第 12 步（停止和再次启动服务、停止实例）、第 13 步中的错误信息，以及更大模型的配置。

<a id="security"></a>

## 安全说明

- vLLM 和 Open WebUI 都绑定在 `127.0.0.1`。不要改成 `0.0.0.0`，也不要在防火墙或 security group 里开放它们的端口。
- 访问需要同时具备已授权的 SSH key，以及 API key 或 Open WebUI 账号。
- 绝不要提交凭据、私钥或 API token。本仓库的 `.gitignore` 排除了常见的这类文件，但它不能代替你自己的谨慎。
- 只为获得授权的研究者创建 Open WebUI 账号，保持注册关闭，并把管理员角色授予尽可能少的人。
- 只使用公开数据或合成的示例。不要在 workshop 中使用真实的患者记录或敏感的研究数据。
- 自己托管模型本身并不意味着满足 HIPAA 或所在机构的合规要求。在处理受监管的数据之前，请先咨询你所在的机构。

<a id="refs"></a>

## 参考资料

- RONIN：[Creating an AI Machine](https://blog.ronin.cloud/create-an-ai-machine/)、[Create a machine](https://blog.ronin.cloud/create-a-machine/)、[Connect with SSH](https://blog.ronin.cloud/connect-to-linux-ssh/)、[Port forwarding with SSH](https://blog.ronin.cloud/port-forwarding-with-ssh/)、[RONIN LINK](https://blog.ronin.cloud/ronin-link/)
- AWS：[Accelerated computing instance types](https://docs.aws.amazon.com/ec2/latest/instancetypes/ac.html)、[AWS Deep Learning AMIs](https://docs.aws.amazon.com/dlami/latest/devguide/what-is-dlami.html)、[Stop and start EC2 instances](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/Stop_Start.html)
- NVIDIA：[CUDA Toolkit release notes（驱动兼容性）](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html)
- uv：[Installation](https://docs.astral.sh/uv/getting-started/installation/)、[Using uv with PyTorch](https://docs.astral.sh/uv/guides/integration/pytorch/)
- PyTorch：[Get started](https://pytorch.org/get-started/locally/)
- Hugging Face Hub：[Command line interface](https://huggingface.co/docs/huggingface_hub/guides/cli)
- Qwen：[Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B)、[Qwen3-32B](https://huggingface.co/Qwen/Qwen3-32B)、[Qwen3-30B-A3B](https://huggingface.co/Qwen/Qwen3-30B-A3B)、[Qwen3-32B-AWQ](https://huggingface.co/Qwen/Qwen3-32B-AWQ)
- vLLM：[Installation](https://docs.vllm.ai/en/stable/getting_started/installation/gpu/)、[Quickstart](https://docs.vllm.ai/en/stable/getting_started/quickstart/)、[OpenAI-compatible server](https://docs.vllm.ai/en/stable/serving/openai_compatible_server/)、[Supported models](https://docs.vllm.ai/en/stable/models/supported_models/)、[Security](https://docs.vllm.ai/en/stable/usage/security/)
- Open WebUI：[Quick start](https://docs.openwebui.com/getting-started/quick-start/)、[Starting with vLLM](https://docs.openwebui.com/getting-started/quick-start/connect-a-provider/starting-with-vllm/)、[Environment variables](https://docs.openwebui.com/reference/env-configuration/)
- OpenAI Python SDK：[openai-python](https://github.com/openai/openai-python)
