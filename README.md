# 拾光 RawGlow

把一整个文件夹的 RAW 原片，自动修成好看的成片：人脸提亮、肤色自然、天空和衣服的颜色贴近相机直出，原片永远不动。

*RawGlow turns a folder of RAW photos into finished 16-bit TIFF masters automatically — faces lifted, skin natural, sky and clothing colours kept close to what the camera saw. Your originals are never modified. [English below](#english).*

## 效果

左边是 darktable 默认冲洗，右边是拾光默认的 `rich` 档，没有任何手动调整。

![帽檐阴影下的人像：左为 darktable 默认，右为拾光](https://github.com/wyy603983403/rawglow/releases/download/v0.1.0/showcase-hat.jpg)
*摄影：fwolny，[原片](https://discuss.pixls.us/t/14077)，CC BY-SA 4.0*

![日落逆光的人像：左为 darktable 默认，右为拾光](https://github.com/wyy603983403/rawglow/releases/download/v0.1.0/showcase-sunset.jpg)
*摄影：Jragon，[原片](https://discuss.pixls.us/t/26313)，CC BY-SA 4.0*

这两张效果图是用上面的原片生成的，按原片的 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) 许可发布，与拾光代码的 MIT 许可无关。图片不放在仓库里，生成流程见 [`.github/workflows/showcase.yml`](.github/workflows/showcase.yml)。

## 它做了什么

1. **冲洗 RAW**：调用 [darktable](https://www.darktable.org/) 5.6.2 把 RAW 冲成 16 位图像。高 ISO 照片自动加上按相机型号校准的降噪，镜头畸变按镜头型号自动校正。
2. **认出画面里的东西**：用 YuNet 找人脸，用 MODNet 抠出人像，用 OneFormer 认出天空、墙面、衣服等区域。
3. **调出好看的“观感”**：曝光、对比、色彩、天空，有三档可选：`natural`（自然）、`vivid`（鲜艳）、`rich`（浓郁，默认）。
4. **以相机直出为参照收尾**：RAW 文件里自带一张相机生成的 JPEG 预览，拾光把它当作“颜色参考”。衣服、皮肤、天空、墙面和鲜艳色块的颜色，都控制在不偏离相机太远的范围内；逆光的人物会单独补光。
5. **轻度修饰人脸**，然后输出原尺寸 16 位 TIFF，保留 EXIF、XMP 和色彩配置文件。

每一步都会记一份 JSON，写明做了什么、改了多少像素，方便你查。

## 先说清楚的几件事

- **原片只读不写**。结果写到新的文件夹；目标文件已存在时会拒绝覆盖。
- **不会替你判断“好不好看”**。程序检查全部通过，只说明没出技术错误，结果里的 `quality_approved` 永远是 `false`，要人自己看过才算数。
- **模型文件不在仓库里**，需要自己下载，见下面的“模型”一节。
- **平台支持**：Linux 已完整验证（包括 NVIDIA GPU 加速）；macOS 可以用 CPU 跑，自动测试在 Mac 上通过，但整套流程还没在 Mac 上大量跑过；Windows 可以直接用（装官方 darktable 安装包和 ExifTool 即可），每次改动都会在 Windows 上用官方安装包从头跑一张样片。三个平台的自动测试都在 CI 上跑。

## 支持哪些相机

每次改动代码，GitHub 都会用下面这些相机的公有领域（CC0）样片，在 Docker 镜像里从头到尾跑一遍：

| 品牌 | 机型（格式） | 结果 |
|---|---|---|
| 索尼 | A7 III（ARW） | 通过 |
| 佳能 | 5D Mark IV（CR2）、R6（CR3） | 通过 |
| 尼康 | Z 6（NEF） | 通过 |
| 富士 | X-T3（RAF，X-Trans） | 通过 |
| 松下 | G9（RW2） | 通过 |
| 奥林巴斯 | E-M1 Mark III（ORF） | 通过 |
| 宾得 | K-3 Mark III（PEF） | 通过 |
| 谷歌 | Pixel 7 Pro（DNG） | 通过 |
| 苹果 | iPhone 12 Pro ProRAW（DNG） | 通过（自动转成 darktable 能读的无压缩 DNG，像素不变） |

其他机型只要 darktable 能打开，一般也能用。镜头不在 [Lensfun](https://lensfun.github.io/) 镜头库里时，会跳过镜头校正、照常出片，并在记录里写明。

## 需要准备

- Python 3.10、3.11 或 3.12
- [darktable](https://www.darktable.org/install/) **5.6.2**（必须是这个版本，保证每次结果一致）
- [ExifTool](https://exiftool.org/)
- Git：`look` 需要在 git clone 下来的目录里运行，每次结果都会记下代码版本

## 安装

```bash
git clone https://github.com/wyy603983403/rawglow.git
cd rawglow
python -m venv .venv
. .venv/bin/activate
pip install -e .
# 用 rich 档（默认）还需要：
pip install -e ".[scene]"
```

检查环境：

```bash
rawglow doctor
```

## 模型

一条命令下载全部模型，每个文件下完都会核对 SHA256，对不上就删掉并报错：

```bash
rawglow models download ./models
# 只用 natural / vivid 档、不需要 OneFormer 时：
rawglow models download ./models --no-scene
```

已经下好的文件会被核对、不会重复下载；文件夹里同名但内容不同的文件不会被覆盖。也可以按下表自己下载，放进同一个文件夹。校验值写在 [`models.lock.yaml`](models.lock.yaml)。

| 文件 | 用途 | 来源 | 许可证 |
|---|---|---|---|
| `face_detection_yunet_2023mar.onnx` | 找人脸 | [opencv/opencv_zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) | MIT |
| `modnet_photographic_portrait_matting.onnx` | 抠人像 | [ZHKKKe/MODNet](https://github.com/ZHKKKe/MODNet)（作者发布在 Google Drive，自动下载用的是 Hugging Face 上内容完全相同的[镜像](https://huggingface.co/DavG25/modnet-pretrained-models)） | Apache-2.0 |
| `oneformer/`（整个文件夹） | 认天空、墙、衣服（仅 `rich` 档） | [shi-labs/oneformer_ade20k_swin_tiny](https://huggingface.co/shi-labs/oneformer_ade20k_swin_tiny)，版本 `05f2812` | MIT |
| `SegFace/`（源代码）+ `model_299.pt`（1.1 GB） | 人脸分区，用于修脸 | [Kartik-3004/SegFace](https://github.com/Kartik-3004/SegFace)，权重在 [kartiknarayan/SegFace](https://huggingface.co/kartiknarayan/SegFace) | MIT |
| `age/` | 判断是不是小孩，小孩修得更轻 | [dima806/facial_age_image_detection](https://huggingface.co/dima806/facial_age_image_detection) | Apache-2.0 |

不想修脸时可以加 `--no-portrait` 跳过最后两项（省下 1.1 GB），运行 `look` 时用 `--retouch off`。

OneFormer 用 ADE20K 数据集训练，SegFace 用 CelebAMask-HQ 数据集训练，这两个数据集的条款都面向研究和教学用途。个人使用一般没有问题；如果要做商业产品，请自行评估。

## 使用

```bash
rawglow look ~/Pictures/trip-raw ~/Pictures/trip-out --models ./models
```

常用选项：

| 选项 | 说明 |
|---|---|
| `--preset natural\|vivid\|rich` | 观感档位，默认 `rich` |
| `--retouch natural\|strong\|off` | 人脸修饰强度，默认 `natural` |
| `--cpu-budget N` | 最多用几个 CPU 核，默认 2 |
| `--backend cuda --device 0` | 用 NVIDIA GPU 加速（仅 Linux、Python 3.12，需 `pip install -e ".[cuda]"`） |

成片在 `输出目录/jobs/` 下面，每张照片一个文件夹，里面有 TIFF 和说明每一步做了什么的 JSON。

## 用 Docker（推荐，Windows / Mac / Linux 都能用）

镜像里已经装好 darktable 5.6.2（官方安装包，核对过校验值）、ExifTool 和全部依赖。直接下载做好的镜像：

```bash
docker pull ghcr.io/wyy603983403/rawglow:0.1.0
docker tag ghcr.io/wyy603983403/rawglow:0.1.0 rawglow
mkdir -p models out && docker run --rm -v "$PWD/models:/models" --entrypoint python rawglow -m rawglow models download /models
docker run --rm -v "$PWD/raw:/in:ro" -v "$PWD/out:/out" -v "$PWD/models:/models:ro" rawglow look /in /out --models /models
```

也可以在代码目录里自己构建：`docker build -t rawglow .`

每次改动代码，GitHub 都会构建这个镜像，并用一张公有领域（CC0）的样片从头到尾跑一遍。

## 参与

欢迎报问题、报告你的相机能不能用、提交代码，见 [CONTRIBUTING.md](CONTRIBUTING.md)。

## 许可证

拾光自己的代码使用 [MIT 许可证](LICENSE)。

拾光的代码里**不包含** darktable，只在运行时调用 darktable。darktable 是独立的软件，使用 [GPL-3.0](https://github.com/darktable-org/darktable/blob/master/LICENSE) 许可证。Docker 镜像里装了未经修改的官方 darktable，它的源代码地址见 [docker/THIRD_PARTY.md](docker/THIRD_PARTY.md)。各模型的许可证见上表。“darktable” 是 darktable 项目的名称，拾光与该项目没有隶属关系。

---

## English

**RawGlow** is an automatic, non-destructive finishing pipeline for RAW photos.

Before/after (left: darktable default, right: RawGlow `rich`, no manual edits) is shown [at the top](#效果). The two sample photos are by fwolny and Jragon from discuss.pixls.us, and the before/after images are CC BY-SA 4.0 like their originals.

What it does, per photo:

1. Develops the RAW with **darktable 5.6.2** (`darktable-cli`): profiled denoise for high ISO, lens correction from EXIF.
2. Finds faces (YuNet), people (MODNet matte) and scene regions such as sky, walls and clothing (OneFormer ADE20K).
3. Applies a look (`natural`, `vivid` or `rich`): exposure, contrast, colour, sky.
4. Uses the camera JPEG embedded in the RAW as a colour reference, so clothing, skin, sky, walls and vivid hues stay close to what the camera rendered; backlit people get a separate fill light, and a photo whose sunlit face would wash out is developed again with less exposure.
5. Light face retouch, then writes an original-size 16-bit TIFF with EXIF/XMP/ICC preserved, plus a JSON audit of every step.

Originals are read only. Passing all checks does not mean the photo looks good: `quality_approved` is always `false` until a person reviews it.

**Requirements:** Python 3.10–3.12, darktable 5.6.2, ExifTool, and a git clone (each run records the code commit). Model weights are not in the repository: `rawglow models download ./models` fetches them from upstream and verifies every SHA-256 (add `--no-scene` to skip OneFormer, `--no-portrait` to skip the 1.1 GB face-retouch models and then run `look --retouch off`).

**Cameras:** CI finishes a CC0 sample from Sony, Canon (CR2, CR3), Nikon, Fujifilm (X-Trans), Panasonic, Olympus, Pentax, Google Pixel DNG and iPhone ProRAW on every change. Apple ProRAW, whose compression darktable cannot decode, is rewritten losslessly to an uncompressed DNG copy first. Lenses missing from Lensfun are skipped and recorded, not fatal.

**Platforms:** Linux is fully validated, including NVIDIA CUDA. macOS runs on CPU. Windows runs natively with the official darktable installer and ExifTool on `PATH` (`python-lcms2` is installed automatically for float ICC transforms); CI develops a sample end to end on Windows on every change. CI runs the test suite on Linux, macOS and Windows.

With Docker (darktable, ExifTool and all dependencies included):

```bash
docker pull ghcr.io/wyy603983403/rawglow:0.1.0 && docker tag ghcr.io/wyy603983403/rawglow:0.1.0 rawglow   # or: docker build -t rawglow .
docker run --rm -v "$PWD/models:/models" --entrypoint python rawglow -m rawglow models download /models
docker run --rm -v "$PWD/raw:/in:ro" -v "$PWD/out:/out" -v "$PWD/models:/models:ro" rawglow look /in /out --models /models
```

Without Docker:

```bash
pip install -e ".[scene]"
rawglow doctor
rawglow models download ./models
rawglow look RAW_DIR OUT_DIR --models MODELS_DIR
```

**Contributing:** see [CONTRIBUTING.md](CONTRIBUTING.md). Camera reports, including "it works", are welcome.

**License:** MIT for RawGlow's own code. darktable is a separate GPL-3.0 program that RawGlow calls at run time; RawGlow's source contains none of its code and is not affiliated with the darktable project. The Docker image contains the unmodified official darktable build; see [docker/THIRD_PARTY.md](docker/THIRD_PARTY.md) for its source code.
