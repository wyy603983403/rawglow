# 参与拾光 RawGlow / Contributing

欢迎提问题、报相机兼容情况、改代码。*English below.*

## 报问题

- 程序出错：用 [“出错了”模板](https://github.com/wyy603983403/rawglow/issues/new?template=bug_report.yml)，附上 `rawglow doctor` 的输出和报错信息。
- 相机能用或不能用：用 [“相机支持”模板](https://github.com/wyy603983403/rawglow/issues/new?template=camera.yml)。能用的报告同样有用，我们会把它加进 README 的相机表。
- **不要上传你不想公开的照片**。Issue 里的附件任何人都能看到。

## 改代码

```bash
git clone https://github.com/wyy603983403/rawglow.git
cd rawglow
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
make lint
make test
```

- 一个 PR 只做一件事，尽量小。
- CI 会在 Linux、macOS、Windows 上用 Python 3.10 和 3.12 跑测试，还会用 10 个品牌的样片从头到尾跑一遍。全部通过才会合并。
- **照片、模型文件和成片不进仓库**。测试用的 RAW 样片只用公有领域（CC0）的，来自 [raw.pixls.us](https://raw.pixls.us/)；该网站连不上时，线上检查会临时下载 `.github/cameras/backups.txt` 里的备用样片，这些不是 CC0，照片和成片都不保存、不公开。
- 改了 `src/rawglow/look.py` 或 `src/rawglow/look_lane.py`，要同步更新 `tests/fixtures/look_cpu_recipe_v1.json` 里记录的这两个文件的 SHA256，否则测试会失败。
- 结果里的 `quality_approved` 永远是 `false`，请不要改成自动判断“好看”。

---

## English

- **Bugs:** use the [bug report form](https://github.com/wyy603983403/rawglow/issues/new?template=bug_report.yml) and include `rawglow doctor` output and the error.
- **Cameras:** use the [camera support form](https://github.com/wyy603983403/rawglow/issues/new?template=camera.yml); "it works" reports are welcome too.
- **Do not attach photos you do not want to be public.**
- **Code:** `pip install -e ".[dev]"`, then `make lint` and `make test`. Keep each pull request to one change. CI must pass on Linux, macOS and Windows (Python 3.10 and 3.12) plus the 10-camera end-to-end run.
- Never commit photos, model weights or outputs. Test RAWs are CC0 samples from raw.pixls.us; while that site is down the online checks download the backups in `.github/cameras/backups.txt`, which are not CC0 and are never kept or published.
- If you change `look.py` or `look_lane.py`, update the source hashes in `tests/fixtures/look_cpu_recipe_v1.json`.
- `quality_approved` stays `false`: a person decides whether a photo looks good.
