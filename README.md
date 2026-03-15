# Rebuilt Face Parsing Project

This is a clean rebuilt project extracted from the currently effective code path of the original workspace.

这是一个从当前工作区“真实生效代码路径”中提炼出来的独立项目。

The goal of this rebuilt version is not only to run, but also to be easy to study.

这个重建版本的目标不只是“能跑”，还要“便于学习”。

## What Is Kept

- Lightweight face parsing training pipeline
- Internal validation split
- Lightweight UNet with MobileNetV2-style encoder
- CrossEntropy + Dice + Boundary loss
- Validation and inference TTA
- Checkpoint saving, metric computation, curve plotting

## What Is Intentionally Removed

- BiSeNet and PIDNet branches
- Model-type branching that is not used by the current default config
- Unused auxiliary PID losses
- Any code path not taken by the current effective training branch

## Project Layout

```text
rebuilt_face_parsing/
├─ config.yaml
├─ train.py
├─ validate.py
├─ infer.py
├─ count_params.py
├─ requirements.txt
├─ pyproject.toml
└─ face_parsing/
   ├─ datasets/
   ├─ engine/
   ├─ losses/
   ├─ models/
   └─ utils/
```

## Principle Overview | 原理概览

1. Training images and masks are matched by filename stem.
   训练图像与标注按文件名主干进行一一配对。

2. A small validation subset is split from the train set.
   训练集中会切分出一小部分作为内部验证集。

3. Images are augmented, normalized, and converted into tensors.
   图像会做增强、归一化，并转换为张量。

4. The model uses a lightweight encoder-decoder segmentation design.
   模型使用轻量级编码器-解码器语义分割结构。

5. The main supervision is CE + Dice, with a stronger boundary regularizer after a shorter warmup.
   主监督由交叉熵和 Dice 组成，边界正则项在更短预热后以更高权重加入。

6. Validation and inference now average predictions across multiple test-time scales and horizontal flips.
   验证和推理阶段现在会对多尺度与水平翻转的预测一起做平均。

7. The default training recipe is now more aggressive: larger batch size, higher learning rate, and tighter class-weight clipping.
   当前默认训练配方也更激进：更大的 batch、更高的学习率，以及更收紧的类别权重截断范围。

## Execution Flow | 执行流

When you run training, the actual call chain is:

当你运行训练时，真实调用链是：

1. `train.py`
2. `face_parsing.datasets.dataset.match_image_mask_pairs`
3. `face_parsing.datasets.dataset.split_samples`
4. `face_parsing.datasets.transforms.SegTrainTransform / SegEvalTransform`
5. `face_parsing.models.lightweight_unet.build_model`
6. `face_parsing.losses.segmentation_loss.SegmentationLoss`
7. `face_parsing.engine.trainer.fit`
8. `face_parsing.engine.evaluator.evaluate`
9. `face_parsing.engine.inference.run_inference` when `train.run_val_data=true`

## Recommended Learning Entry Points | 推荐学习入口

1. Start from `config.yaml` to understand all runtime switches.
   先看 `config.yaml`，明确训练究竟启用了哪些开关。

2. Read `train.py` to understand how modules are assembled.
   再看 `train.py`，理解各模块如何串起来。

3. Read `datasets/` to understand how data enters the model.
   接着看 `datasets/`，理解数据如何进入模型。

4. Read `models/` to understand the forward computation graph.
   再看 `models/`，理解前向传播图是如何构建的。

5. Read `losses/` and `engine/trainer.py` to understand optimization.
   然后看 `losses/` 与 `engine/trainer.py`，理解优化目标和训练闭环。

6. Finally read `engine/evaluator.py`, `engine/inference.py`, and `utils/tta.py`.
   最后看验证、推理和 TTA，理解模型如何被评估与落地使用。

For a detailed learning path, read `LEARNING_GUIDE.md`.

如果想按更细的步骤学习，请继续看 `LEARNING_GUIDE.md`。

## Install

```bash
pip install -r requirements.txt
```

## Run

```bash
cd rebuilt_face_parsing
pip install -r requirements.txt
python train.py --config config.yaml
python validate.py --config config.yaml --checkpoint runs/baseline/best.pt --source internal
python infer.py --config config.yaml --checkpoint runs/baseline/best.pt --output-dir outputs
python count_params.py --config config.yaml
```