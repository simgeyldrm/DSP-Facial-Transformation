function liveTryOn(seconds)
% Capture webcam frames and apply lipstick and glasses (FR13).
% Usage: liveTryOn(30). Close the window to stop.
% Requires MATLAB USB Webcams support; automatic detection uses Computer Vision Toolbox.
if nargin < 1, seconds = 30; end
cam = webcam;
catalog = productCatalog();
window = figure('Name', 'Live virtual try-on (close the window to stop)');
startTime = tic;
while ishandle(window) && toc(startTime) < seconds
    t = tic;
    frame = im2double(snapshot(cam));
    frame = imresize(frame, 0.5);
    face = detectFace(frame, [], true);
    if ~isempty(face)
        frame = applyLipstick(frame, face, catalog.lipstick(1).color, 0.8);
        frame = addGlasses(frame, face, catalog.glasses(1).frames, catalog.glasses(1).lens);
    end
    imshow(frame);
    title(sprintf('%.1f frames/s', 1 / toc(t)));
    drawnow;
end
clear cam;
end
