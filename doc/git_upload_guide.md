# MyLip Git 上传流程

## 目标

这个流程用于把当前项目整理成一个独立的 Git 代码仓库，只上传代码、配置、说明文档和必要的目录结构，不上传数据集、训练日志、checkpoint 和本地大文件。

当前项目里建议保留上传的内容：

- `lipreading/`
- `configs/`
- `preprocessing/`
- `legacy_preprocessing/`
- `generate_landmarks/` 下的脚本
- `labels/`
- `models/README.md`
- `datasets/README.md`
- `datasets/audio_data/README.md`
- `datasets/visual_data/README.md`
- `train_logs/README.md`
- `main.py`
- `FLOPs.py`
- `requirements.txt`
- `README.md`
- `doc/`

当前项目里建议忽略的内容：

- `data/`
- `LRW_skeleton/`
- `datasets/audio_data/` 里的真实数据
- `datasets/visual_data/` 里的真实数据
- `train_logs/` 里的训练日志、曲线图、checkpoint
- `generate_landmarks/*.dat`
- 所有 `*.pth`、`*.pt`、`*.ckpt` 等模型文件

## 已生成的 `.gitignore`

根目录的 [`.gitignore`](/Users/lyy/Documents/mylip/.gitignore) 已按当前项目结构更新，核心策略是：

- 直接忽略数据集目录和训练产物
- 保留 `datasets/`、`train_logs/`、`models/` 这类目录中的说明文件
- 忽略 checkpoint、权重、`.dat` 这类大文件

## 推荐上传步骤

1. 进入项目目录。

```bash
cd /Users/lyy/Documents/mylip
```

2. 确认当前目录不是你想复用的旧仓库根目录。

```bash
git rev-parse --show-toplevel
```

如果输出不是 `/Users/lyy/Documents/mylip`，说明当前项目还没有独立仓库。你这个项目目前实际挂在外层 `/Users/lyy` 仓库下，所以应该在本目录单独初始化。

3. 在项目根目录初始化独立 Git 仓库。

```bash
git init
git branch -M main
```

4. 检查忽略规则是否生效。

```bash
git status --short --ignored
```

重点确认下面这些路径显示为 ignored，而不是 staged：

- `data/`
- `LRW_skeleton/`
- `datasets/audio_data/`
- `datasets/visual_data/`
- `train_logs/`
- `generate_landmarks/shape_predictor_68_face_landmarks.dat`
- `generate_landmarks/shape_predictor_68_face_landmarks_GTX.dat`

5. 把代码和说明文件加入暂存区。

```bash
git add .
git status
```

这一步应该只看到代码、配置、README、脚本等文件被加入，不应该看到数据集或 `.pth` 等大文件。

6. 提交第一次版本。

```bash
git commit -m "Initial commit: lipreading codebase"
```

7. 在 GitHub 或 Gitee 上新建一个空仓库，然后绑定远端。

GitHub 示例：

```bash
git remote add origin git@github.com:<your-name>/<your-repo>.git
```

如果你用 HTTPS：

```bash
git remote add origin https://github.com/<your-name>/<your-repo>.git
```

8. 推送到远端。

```bash
git push -u origin main
```

## 如果你之前误加过大文件

如果某些数据集或 checkpoint 已经被 `git add` 过，但还没提交，先执行：

```bash
git rm -r --cached data LRW_skeleton datasets/audio_data datasets/visual_data train_logs
git rm --cached generate_landmarks/*.dat
git rm --cached *.pth *.pt *.ckpt
git add .
git status
```

如果已经提交过大文件，再推送前需要先移除这些历史提交里的大文件，否则远端仍可能拒绝。

## 上传后建议检查

推送成功后，在远端仓库确认下面几点：

- 能看到 `lipreading/`、`configs/`、`preprocessing/` 等代码目录
- 能看到 `datasets/audio_data/README.md` 和 `datasets/visual_data/README.md`
- 看不到 `data/`、`LRW_skeleton/`、`.pth`、`.dat`、训练日志目录内容
- 仓库首页可以直接说明数据集和权重需要用户自行下载

## 可选补充

如果你后面还想把预训练权重也托管到远端，不建议直接进 Git 主仓库。更合适的做法是：

- 用 GitHub Release 或网盘分享权重
- 在 `README.md` 里写下载链接
- 或者单独引入 Git LFS，但不建议先和数据集一起混在主仓库里
