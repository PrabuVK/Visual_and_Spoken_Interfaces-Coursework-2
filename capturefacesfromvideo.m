%{
IMPORTANT NOTE:
must run "simpleFaceRecognition.m" first to create newnet model
%}
load newnet;
% Create the face detector object.
faceDetector = vision.CascadeObjectDetector('FrontalFaceCART','MinSize',[150,150]);

% Here the loop runs for 300 times you can change the threshold (n) based on the number of training data you need
n = 300;

% change str to s01,s02,s03,.... for saving  upto how many subjects you want to save for saving in respective folders for 
% imwrite in line 88

str = 's01';

% Create the point tracker object.
pointTracker = vision.PointTracker('MaxBidirectionalError', 2);

% Create the webcam object.
cam = webcam();

% Capture one frame to get its size.
videoFrame = snapshot(cam);
frameSize = size(videoFrame);

% Create the video player object.
videoPlayer = vision.VideoPlayer('Position', [100 100 [frameSize(2), frameSize(1)]+30]);
runLoop = true;
numPts = 0;
frameCount = 0;
i=1;
%-------------------------  Start  -------------------------
while runLoop && frameCount < n

    % Get the next frame.
    videoFrame = snapshot(cam);
    videoFrameGray = rgb2gray(videoFrame);
    frameCount = frameCount + 1;

    if numPts < 10
        % Detection mode by camshift
        bbox = faceDetector.step(videoFrameGray);

        if ~isempty(bbox)
            % Find corner points inside the detected region.
            points = detectMinEigenFeatures(videoFrameGray, 'ROI', bbox(1, :));

            % Re-initialize the point tracker.
            xyPoints = points.Location;
            numPts = size(xyPoints,1);
            release(pointTracker);
            initialize(pointTracker, xyPoints, videoFrameGray);

            % Save a copy of the points.
            oldPoints = xyPoints;

            % Convert the rectangle represented as [x, y, w, h] into an
            % M-by-2 matrix of [x,y] coordinates of the four corners. This
            % is needed to be able to transform the bounding box to display
            % the orientation of the face.
            bboxPoints = bbox2points(bbox(1, :));

            % Convert the box corners into the [x1 y1 x2 y2 x3 y3 x4 y4]
            % format required by insertShape.
            bboxPolygon = reshape(bboxPoints', 1, []);

            % Display a bounding box around the detected face.
            videoFrame = insertShape(videoFrame, 'Polygon', bboxPolygon, 'LineWidth', 3);

            % Display detected corners.
            videoFrame = insertMarker(videoFrame, xyPoints, '+', 'Color', 'white');
        end

    else
        % Tracking mode.
        [xyPoints, isFound] = step(pointTracker, videoFrameGray);
        visiblePoints = xyPoints(isFound, :);
        oldInliers = oldPoints(isFound, :);

        numPts = size(visiblePoints, 1);

        if numPts >= 10
            % Estimate the geometric transformation between the old points
            % and the new points.
            [xform, oldInliers, visiblePoints] = estimateGeometricTransform(...
                oldInliers, visiblePoints, 'similarity', 'MaxDistance', 4);

            % Apply the transformation to the bounding box.
            bboxPoints = transformPointsForward(xform, bboxPoints);

            % Convert the box corners into the [x1 y1 x2 y2 x3 y3 x4 y4]
            % format required by insertShape.
            bboxPolygon = reshape(bboxPoints', 1, []);
            % Added and Commented
            % imwrite(videoFrame,[ 'C:\Users\desmond chin\OneDrive\Resources\Photos\',str,'\',int2str(i), '.jpg']); 
            [img,face] = cropface(videoFrame);
            % figure(3);imshow(img)
            % face value is 1 when it detects face in image or 0
            if face == 1
               img = imresize(img,[227 227]);
               predict = classify(newnet,img);
                if predict==people{1}
                  % fprintf('The face detected is %s\r',people{1});
                  % title(people{1});
                  feedbackstr = people{1};
                elseif  predict==people{2}
                  % fprintf('The face detected is %s\r',people{2});
                  % title(people{2});
                  feedbackstr = people{2};
                elseif  predict==people{3}
                  % fprintf('The face detected is %s\r',people{3});
                  % title(people{3});
                  feedbackstr = people{3};
                elseif  predict==people{4}
                  % fprintf('The face detected is %s\r',people{4});
                  % title(people{4});
                  feedbackstr = people{4};
                elseif  predict==people{5}
                  % fprintf('The face detected is %s\r',people{4});
                  % title(people{4});
                  feedbackstr = people{5};
                elseif  predict==people{6}
                  % fprintf('The face detected is %s\r',people{4});
                  % title(people{4});
                  feedbackstr = people{6};
                end	 
            else 
               % disp("No Faces detected\r")
               % title('No Faces detected');
               feedbackstr = 'No Faces detected';
            end
            % End of Added ad Commented
            % Display a bounding box around the face being tracked.
            videoFrame = insertShape(videoFrame, 'Polygon', bboxPolygon, 'LineWidth', 3);

            % Display tracked points.
            videoFrame = insertMarker(videoFrame, visiblePoints, '+', 'Color', 'white');


            position = [100 100]; % [x y] coordinates of the bottom-left corner of the text box
            text_str = feedbackstr; % The text you want to insert
            videoFrame = insertText(videoFrame, position, text_str, 'FontSize', 24, 'BoxColor', 'red', 'BoxOpacity', 0.4, 'TextColor', 'white');

            
            % Reset the points.
            oldPoints = visiblePoints;
            setPoints(pointTracker, oldPoints);
            i = i+1;
        end

    end

    % Display the annotated video frame using the video player object.
    step(videoPlayer, videoFrame);

    % Check whether the video player window has been closed.
    runLoop = isOpen(videoPlayer);
end
%-------------------------  End  -------------------------
% Clean up.
clear cam;
release(videoPlayer);
release(pointTracker);
release(faceDetector);
