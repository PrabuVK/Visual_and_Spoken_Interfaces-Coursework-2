%% - Training and Save Section
clc;
clear all;
close all;
warning off;

disp("Starting gesture recognition training...");

% Parameters
gesture_labels = {'0','1','2','3','4','5'};  % Label folders
n = numel(gesture_labels);
gestureFolder = 'C:\Users\prabu\Downloads\VSI_matlab\Session_8\gesturing\gesturing\';

% Create Datastore
imds = imageDatastore(gestureFolder, ...
    'IncludeSubfolders', true, ...
    'LabelSource', 'foldernames');

% Preprocessing (resize for AlexNet)
imds.ReadFcn = @(loc) imresize(imread(loc), [227, 227]);

% Split into Train/Test
[Train, Test] = splitEachLabel(imds, 0.8, 'randomized');

% Setup Modified AlexNetoptio
net = alexnet;
layers = net.Layers;
layers(23) = fullyConnectedLayer(n);     % Replace last FC layer with 6 outputs
layers(25) = classificationLayer;

% Training Options
learning_rate = 0.000008;
opts = trainingOptions('rmsprop', ...
    'InitialLearnRate', learning_rate, ...
    'MaxEpochs', 40, ...
    'MiniBatchSize', 64, ...
    'Plots', 'training-progress', ...
    'Verbose', false);

% Train the Network
[newGestureNet, info] = trainNetwork(Train, layers, opts);
save newGestureNet;

% Evaluate Accuracy
[predictedLabels, scores] = classify(newGestureNet, Test);
trueLabels = Test.Labels;

accuracy = mean(predictedLabels == trueLabels);
fprintf('The accuracy of the test set is %.2f %% \n', accuracy * 100);

% Confusion matrix
figure;
confusionchart(trueLabels, predictedLabels);
title('Gesture Classification Confusion Matrix');

% Predict on New Image
% Replace with your own image for testing
testImg = imread('C:\Users\prabu\Downloads\VSI_matlab\Session_8\gesturing\gesturing\1\5.png');
testImgResized = imresize(testImg, [227, 227]);

[predictedGesture, confScore] = classify(newGestureNet, testImgResized);

figure;
imshow(testImg);
title(['Predicted Gesture: ', char(predictedGesture), ' (', num2str(max(confScore)*100, '%.2f'), '% confidence)']);

% Optional: match label to human-readable
for i = 1:n
    if predictedGesture == gesture_labels{i}
        fprintf('The gesture detected is: %s\n', gesture_labels{i});
        break;
    end
end


%% - Camera display and Test Section
clc; close all; clear all;
disp("Setup will take up about 50secs...")
warning off
c=webcam;
load newGestureNet;
x=500;
y=300;
height=600;
width=600;
bboxes=[x y height width];
videoFrame=c.snapshot;
frameSize = size(videoFrame);
% Create the video player object.
videoPlayer = vision.VideoPlayer('Position', [100 100 [frameSize(2), frameSize(1)]+30]);
while true
    % e=c.snapshot;
    videoFrame=c.snapshot;
    IFaces = insertObjectAnnotation(videoFrame,'rectangle',bboxes,'Processing Area');  
    es=imcrop(videoFrame,bboxes);
    es=imresize(es,[227 227]);
    label=classify(newGestureNet,es);
    IFaces = insertText(IFaces, [120 120],char(label), 'FontSize', 24, 'BoxColor', 'blue', 'BoxOpacity', 0.4, 'TextColor', 'white');
    step(videoPlayer, IFaces);
end