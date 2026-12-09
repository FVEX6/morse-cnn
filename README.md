# MORSE 声呐图像分类基线

`train_morse_cnn.m` 支持 ResNet-18、SqueezeNet、MobileNetV2、ShuffleNet、VGG-16 和 VGG-19 的迁移学习。使用 MATLAB R2024b、Deep Learning Toolbox 和所选模型的预训练权重支持包。SqueezeNet 随工具箱提供。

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
