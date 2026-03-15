# Learning Guide

This file explains how to study the rebuilt project without getting lost in implementation details too early.

这个文件用于说明：如何学习这个重建项目，而不是一上来就陷入实现细节。

## Step 1: Understand The Problem

The project solves semantic face parsing.

这个项目解决的是“人脸语义分割”问题。

Input:

- a face image

输出目标：

- a per-pixel class mask for skin, eyes, brows, hair, lips, cloth, and so on

## Step 2: Understand The Runtime Contract

The runtime contract is defined by `config.yaml`.

项目运行时的“契约”由 `config.yaml` 决定。

You should first answer these questions:

你先回答下面几个问题：

1. Where is the data root?
2. How many classes are predicted?
3. What augmentations are active?
4. Which losses are enabled?
5. Is internal validation enabled?
6. Is post-training inference enabled?
7. What TTA settings are active?

## Step 3: Read The Top-Level Pipeline

Read `train.py` from top to bottom.

按顺序读 `train.py`。

The purpose is to understand orchestration rather than math.

这一阶段的目的不是看数学，而是看“流程编排”。

You should identify these stages:

你要识别出这些阶段：

1. Parse args and load config
2. Fix random seed and choose device
3. Build train/val sample lists
4. Build transforms and dataloaders
5. Build model
6. Build loss / optimizer / scheduler / scaler
7. Run training loop
8. Optionally run post-train inference

## Step 4: Understand Data Before Model

Read `face_parsing/datasets/dataset.py` and `face_parsing/datasets/transforms.py`.

先学数据，再学模型。

Why:

原因：

- if you do not know what tensor shape enters the model, model code is hard to understand
- if you do not know how masks are transformed, loss code is hard to understand

Focus on these ideas:

重点理解：

1. Image-mask pairing by filename stem
2. Internal validation split from train data
3. Synchronized image-mask transforms
4. Why mask resizing uses nearest interpolation
5. Why horizontal flip must swap left/right labels

## Step 5: Understand The Model As A Shape Transformation Process

Read `face_parsing/models/lightweight_unet.py` and `face_parsing/models/blocks.py`.

把模型理解成“张量形状不断变化的过程”。

You should track:

你应该追踪：

1. Input image shape
2. Encoder feature pyramid shapes
3. Decoder upsampling path
4. Final logits shape

The key idea is:

核心思想是：

- the encoder compresses space and enriches semantics
- the decoder restores resolution while injecting shallow details through skip connections

## Step 6: Understand Why The Loss Is Not Only CE

Read `face_parsing/losses/segmentation_loss.py`, `face_parsing/losses/dice.py`, and `face_parsing/losses/boundary.py`.

重点不是背公式，而是理解每一项补什么短板。

1. CE teaches class discrimination pixel by pixel.
   CE 负责逐像素类别判别。

2. Dice improves region overlap quality.
   Dice 强化区域重叠质量。

3. Boundary loss emphasizes contour consistency.
   Boundary loss 强调边界轮廓质量。

4. Warmup prevents unstable early optimization.
   Warmup 用来避免训练初期边界项过早干扰主学习目标。

## Step 7: Understand The Full Training Loop

Read `face_parsing/engine/trainer.py`.

这是整个项目最重要的学习文件之一。

Understand these questions:

重点问题：

1. What happens in one batch?
2. When does `optimizer.step()` happen?
3. When does `scheduler.step()` happen?
4. How is `best.pt` chosen?
5. Why is validation metric `f_score` used instead of training loss?

## Step 8: Understand Evaluation And Inference

Read `face_parsing/engine/evaluator.py`, `face_parsing/engine/inference.py`, and `face_parsing/utils/tta.py`.

这一部分回答的是：训练完以后，模型如何被可靠地使用。

Pay attention to:

1. Why evaluation uses `model.eval()` and `torch.no_grad()`
2. Why TTA averages logits instead of final class IDs
3. Why inference restores masks to original image size
4. Why palette masks are convenient for visualization

## Step 9: Understand Metrics And Logging

Read `face_parsing/utils/metrics.py`, `face_parsing/utils/checkpoint.py`, and `face_parsing/utils/plotting.py`.

你会明白项目是如何判断“模型是否变好了”。

## Step 10: Practice With Controlled Experiments

After you understand the code, try changing only one thing at a time.

学完后，建议你做控制变量实验。

Recommended experiments:

1. Disable boundary loss and compare validation F-score.
2. Disable Dice and compare mask smoothness.
3. Set `train.use_internal_val=false` and observe behavior changes.
4. Change `tta_scales` and compare validation/inference stability.
5. Reduce input size and compare parameter efficiency versus accuracy.

## Suggested Study Rhythm

1. First pass: only understand file roles.
2. Second pass: track tensors and data flow.
3. Third pass: understand why each design was chosen.
4. Fourth pass: modify config and observe outcomes.

建议学习节奏：

1. 第一遍只看模块职责。
2. 第二遍追踪数据流和张量形状。
3. 第三遍理解每个设计选择背后的原因。
4. 第四遍通过改配置做实验验证理解。