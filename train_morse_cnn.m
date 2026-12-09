function [net, result] = train_morse_cnn(modelName, trainImages, validationImages, options)
%TRAIN_MORSE_CNN Fine-tune a CNN using an existing train/validation split.
arguments
    modelName (1,1) string {mustBeMember(modelName, ...
        ["resnet18","squeezenet","mobilenetv2","shufflenet","vgg16","vgg19"])}
    trainImages (1,1) matlab.io.datastore.ImageDatastore
    validationImages (1,1) matlab.io.datastore.ImageDatastore
    options.MaxEpochs (1,1) double {mustBeInteger,mustBePositive} = 10
    options.MiniBatchSize (1,1) double {mustBeInteger,mustBePositive} = 32
    options.InitialLearnRate (1,1) double {mustBePositive,mustBeFinite} = 1e-4
    options.ExecutionEnvironment (1,1) string ...
        {mustBeMember(options.ExecutionEnvironment,["auto","cpu","gpu"])} = "auto"
end

trainLabels = trainImages.Labels;
validationLabels = validationImages.Labels;
if isempty(trainLabels) || isempty(validationLabels) || ...
        any(isundefined(trainLabels)) || any(isundefined(validationLabels))
    error("MORSE:MissingLabels", "Both image sets must have a label for every image.");
end

classNames = categories(removecats(trainLabels));
if numel(classNames) < 2 || any(~ismember(string(validationLabels), string(classNames)))
    error("MORSE:InvalidClasses", ...
        "Training requires at least two classes. Every validation class must occur in training.");
end

trainPaths = string(trainImages.Files);
validationPaths = string(validationImages.Files);
if ispc
    trainPaths = lower(trainPaths);
    validationPaths = lower(validationPaths);
end
if any(ismember(validationPaths, trainPaths))
    error("MORSE:OverlappingFiles", "Training and validation contain a common image path.");
end

trainImages = subset(trainImages, 1:numel(trainLabels));
validationImages = subset(validationImages, 1:numel(validationLabels));
trainImages.Labels = categorical(string(trainLabels), classNames);
validationImages.Labels = categorical(string(validationLabels), classNames);

net = imagePretrainedNetwork(modelName, NumClasses=numel(classNames));
inputSize = net.Layers(1).InputSize;
trainData = augmentedImageDatastore(inputSize(1:2), trainImages, ...
    ColorPreprocessing="gray2rgb");
validationData = augmentedImageDatastore(inputSize(1:2), validationImages, ...
    ColorPreprocessing="gray2rgb");

trainOptions = trainingOptions("sgdm", ...
    MaxEpochs=options.MaxEpochs, ...
    MiniBatchSize=options.MiniBatchSize, ...
    InitialLearnRate=options.InitialLearnRate, ...
    Shuffle="every-epoch", ...
    ValidationData=validationData, ...
    OutputNetwork="last-iteration", ...
    ExecutionEnvironment=options.ExecutionEnvironment, ...
    Verbose=false);

[net, info] = trainnet(trainData, net, "crossentropy", trainOptions);
reset(validationData);
scores = minibatchpredict(net, validationData, ...
    MiniBatchSize=options.MiniBatchSize, ...
    ExecutionEnvironment=options.ExecutionEnvironment);
predicted = scores2label(scores, classNames);
expected = validationImages.Labels(:);
predicted = categorical(string(predicted(:)), classNames);

result.ModelName = modelName;
result.ClassOrder = string(classNames);
result.Accuracy = mean(expected == predicted);
result.ConfusionMatrix = confusionmat(expected, predicted, ...
    Order=categorical(classNames, classNames));
result.Predictions = table(string(validationImages.Files(:)), expected, predicted, ...
    VariableNames=["File","TrueLabel","PredictedLabel"]);
result.TrainingInfo = info;
end
