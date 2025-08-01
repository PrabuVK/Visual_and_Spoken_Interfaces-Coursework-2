% Number of subject folders containing facial images for training
n = 8;

% Note: You can manually stop the training progress plot once the accuracy reaches your desired level

% Loop through all subject folders to crop and save facial images
% Commented section for alternate folder-based cropping
%{
for i =1:n
    str = ['s0',int2str(i)];
    ds1 = imageDatastore(['C:\Users\desmond chin\OneDrive\Resources\Photos\',str],'IncludeSubfolders',true,'LabelSource','foldernames');
    cropandsave(ds1,str);
end
%}

% List of all people classes including emotional states
people = {'Jerry', 'Madonna','Mindy', 'Ben Afflek','Elton John','Prabu','Prabu-Happy','Prabu-Sad'};

% Loop to apply cropping on each person's dataset
for i =1:n
    str = people{i}; 
    % Load images for each person from their folder
    ds1 = imageDatastore(['C:\Users\prabu\Downloads\VSI_matlab\Faces\Faces\train\',str],'IncludeSubfolders',true,'LabelSource','foldernames');
    
    % Directory where cropped images will be saved
    dirName = fullfile('C:\Users\prabu\Downloads\VSI_matlab\Faces\Faces\cropped\',str);
    if ~exist(dirName, 'dir')
        mkdir(dirName);
    end
    
    % Crop and save images using the cropandsave function
    cropandsave(ds1,char(str));
end

% Create datastore for the cropped images
im = imageDatastore('C:\Users\prabu\Downloads\VSI_matlab\Faces\Faces\cropped\','IncludeSubfolders',true,'LabelSource','foldernames');

% Resize images to match AlexNet input size
im.ReadFcn = @(loc)imresize(imread(loc),[227,227]);

% Split dataset into 80% training and 20% testing
[Train ,Test] = splitEachLabel(im,0.8,'randomized');

% Modify the final layers of AlexNet for 8-class classification
fc = fullyConnectedLayer(n); % New fully connected layer for 8 people
net = alexnet;
ly = net.Layers;
ly(23) = fc;
cl = classificationLayer;
ly(25) = cl;

% Training options: you can tune learning rate and epochs here
learning_rate = 0.000008;
opts = trainingOptions("rmsprop","InitialLearnRate",learning_rate,'MaxEpochs', 20,'MiniBatchSize',64,'Plots','training-progress');

% Train the network with the modified layers
[newnet,info] = trainNetwork(Train, ly, opts);

% Predict labels on the test dataset
[predict,scores] = classify(newnet,Test);
names = Test.Labels;
pred = (predict==names);
s = size(pred);
acc = sum(pred)/s(1);

% Display test set accuracy
fprintf('The accuracy of the test set is %f %% \n',acc*100);

% Save trained network
save newnet;

%% Prediction Phase – Test on a new image

% Load new image for prediction
img = imread('C:\Users\prabu\Downloads\VSI_matlab\Faces\Faces\train\Prabu\6.jpg'); 

% Crop face from image
[img,face] = cropface(img);

% Display cropped image
figure
imshow(img)

% If face detected, resize and classify
if face == 1
   img = imresize(img,[227 227]);
   predict = classify(newnet,img);
   
   % Display predicted identity
   if predict==people{1}
      fprintf('The face detected is %s\n',people{1});
   elseif  predict==people{2}
      fprintf('The face detected is %s\n',people{2});
   elseif  predict==people{3}
      fprintf('The face detected is %s\n',people{3});
   elseif  predict==people{4}
      fprintf('The face detected is %s\n',people{4});
   elseif  predict==people{5}
      fprintf('The face detected is %s\n',people{5});
   elseif  predict==people{6}
      fprintf('The face detected is %s\n',people{6});
   elseif  predict==people{7}
      fprintf('The face detected is %s\n',people{7});
   elseif  predict==people{8}
      fprintf('The face detected is %s\n',people{8});
   end	 
else 
   disp("No Faces detected")
end

% Optional: use [predict,score] = classify(newnet,img) to also view prediction confidence
