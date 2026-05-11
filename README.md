# 数字空间目标检测对抗补丁实验（YOLOv8）

本项目用于课程报告《数字空间下目标检测模型的对抗性补丁攻击研究》的代码复现，核心包含：

- 对抗补丁参数化与梯度优化
- EoT 随机变换（仿射、色彩抖动、高斯模糊）
- 攻击前后检测分数对比

## 1. 环境安装

在项目根目录执行：

```powershell
.\.venv\Scripts\python -m pip install -r requirements.txt
```

## 2. 准备数据

将待攻击图片放入一个目录（例如 `data\person_images`），支持 `jpg/png/jpeg/bmp/webp`。

建议：先放 20~50 张含行人的 COCO 风格图片，用于快速验证攻击效果。

## 3. 运行攻击脚本

```powershell
.\.venv\Scripts\python src\adv_patch_yolov8.py --image-dir data\person --config configs\adv_patch_config.yaml --output-dir outputs
```


## 4. 输出结果

脚本会打印：

- `Before Attack`：攻击前平均最大行人置信度、检测率
- `After Attack`：攻击后平均最大行人置信度、检测率

并保存：

- `outputs/optimized_patch.png`：优化得到的补丁图案
- `outputs/clean_preview.png`：原图示例
- `outputs/attacked_preview.png`：注入补丁后的示例

## 5. 参数建议（与报告章节对齐）

- `patch.area_ratio=0.03`：对应“补丁面积占比约 3%”
- `eot.*`：对应“数字化 EoT 变换”
- `attack.target_class_id=0`：COCO 的 person 类别
- `train.iterations`：控制优化轮数，建议 300~1000

## 6. 注意事项

- 此代码用于模型鲁棒性研究和课程实验，请在授权数据与合规环境中使用。
- 当前评估指标是“行人最大置信度/检测率代理指标”，不是完整 COCO mAP 评估。
