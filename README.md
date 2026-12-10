# MORSE 声呐图像分类基线

`train_morse_cnn.m` 支持 ResNet-18、SqueezeNet、MobileNetV2、ShuffleNet、VGG-16 和 VGG-19 的迁移学习。使用 MATLAB R2024b、Deep Learning Toolbox、Statistics and Machine Learning Toolbox 和所选模型的预训练权重支持包。SqueezeNet 的预训练权重随 Deep Learning Toolbox 提供。

将训练图像和验证图像分别放在两个目录，每个目录按类名建立子目录。用自己的路径替换示例路径。比较多个模型时，每次传入同一对数据集。

```matlab
rng(42);
trainImages = imageDatastore("train", IncludeSubfolders=true, LabelSource="foldernames");
validationImages = imageDatastore("validation", IncludeSubfolders=true, LabelSource="foldernames");

[net, result] = train_morse_cnn("squeezenet", trainImages, validationImages);
fprintf("Validation accuracy = %.2f%%\n", 100 * result.Accuracy);
confusionchart(result.ConfusionMatrix, cellstr(result.ClassOrder));
```

其余模型名为 `resnet18`、`mobilenetv2`、`shufflenet`、`vgg16` 和 `vgg19`。函数按各模型的输入尺寸调整图像，返回逐帧预测以及由同一预测计算的准确率和混淆矩阵。

训练和验证目录应包含不同采集批次或不同轨迹。函数检查两边是否含有相同文件路径。移动或复制到不同路径的同一张图，需要在准备数据时去重。

## 验证范围

统一入口使用 `imagePretrainedNetwork` 和 `trainnet`，默认训练参数沿用原实验的 SGDM、10 个 epoch、批量大小 32 和学习率 0.0001。SqueezeNet 已在 MATLAB R2024b 中完成训练、预测和混淆矩阵核验。其余模型需安装各自的 MathWorks 权重支持包，本入口尚未逐一完成端到端验证。论文表 V 的历史划分和运行记录未随代码发布，复测时应保存实际使用的验证名单与逐帧预测。
