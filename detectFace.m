function face = detectFace(img, manualBox, silent)
% Find the largest face and eye/nose/mouth regions (FR2, FR3).
% Usage: face = detectFace(img) for automatic detection.
%        face = detectFace(img, [x y width height]) for a supplied box.
%        face = detectFace(img, [], true) returns [] on failure (webcam).
% Uses vision.CascadeObjectDetector; manual selection if unavailable.
% Regions fall back to face proportions when a part detector fails.
% face.box and region boxes use [x y width height].
% face.points contains 10 box-derived reference points, not dense landmarks.
% left/right refer to image coordinates. Only the largest face is edited.

if nargin < 2, manualBox = []; end
if nargin < 3, silent = false; end
face = [];

if ~isempty(manualBox)
    boxes = manualBox;
else
    boxes = [];
    try
        detector = vision.CascadeObjectDetector('FrontalFaceCART');
        detector.MergeThreshold = 6;
        boxes = step(detector, im2uint8(img));
    catch
    end
    if isempty(boxes)
        if silent, return; end
        warning('Automatic face detection failed. Please select the face with the mouse.');
        f = figure; imshow(img);
        title('Drag a rectangle around the face');
        boxes = round(getrect);
        close(f);
    end
end

[~, largest] = max(boxes(:,3) .* boxes(:,4));
k = double(boxes(largest, :));
face.box = k;
face.allFaces = boxes;
x = k(1); y = k(2); w = k(3); h = k(4);

face.leftEye = [x + 0.17*w, y + 0.31*h, 0.26*w, 0.14*h];
face.rightEye = [x + 0.57*w, y + 0.31*h, 0.26*w, 0.14*h];
face.nose  = [x + 0.38*w, y + 0.45*h, 0.24*w, 0.25*h];
face.mouth   = [x + 0.30*w, y + 0.74*h, 0.40*w, 0.20*h];

face.mouth  = detectPart(img, 'Mouth', [x, y + 0.62*h, w, 0.38*h], face.mouth);
face.nose = detectPart(img, 'Nose',  [x + 0.2*w, y + 0.35*h, 0.6*w, 0.4*h], face.nose);
eyePair = detectPart(img, 'EyePairBig', [x, y + 0.15*h, w, 0.40*h], []);
if ~isempty(eyePair)
    face.leftEye = [eyePair(1), eyePair(2), eyePair(3)/2, eyePair(4)];
    face.rightEye = [eyePair(1) + eyePair(3)/2, eyePair(2), eyePair(3)/2, eyePair(4)];
end

center = @(b) [b(1) + b(3)/2, b(2) + b(4)/2];
face.points.leftEye   = center(face.leftEye);
face.points.rightEye   = center(face.rightEye);
face.points.noseTip = center(face.nose) + [0, 0.2*face.nose(4)];
face.points.mouthCenter = center(face.mouth);
face.points.mouthLeft  = [face.mouth(1) + 0.08*face.mouth(3), face.points.mouthCenter(2)];
face.points.mouthRight  = [face.mouth(1) + 0.92*face.mouth(3), face.points.mouthCenter(2)];
face.points.chin     = [x + 0.5*w, y + 1.02*h];
face.points.forehead     = [x + 0.5*w, y + 0.12*h];
face.points.leftCheek = [x + 0.22*w, y + 0.63*h];
face.points.rightCheek = [x + 0.78*w, y + 0.63*h];
end

function box = detectPart(img, model, region, fallback)
box = fallback;
[H, W, ~] = size(img);
x1 = max(1, round(region(1)));             y1 = max(1, round(region(2)));
x2 = min(W, round(region(1) + region(3)));  y2 = min(H, round(region(2) + region(4)));
try
    d = vision.CascadeObjectDetector(model);
    b = step(d, im2uint8(img(y1:y2, x1:x2, :)));
catch
    return;
end
if isempty(b), return; end
[~, i] = max(b(:,3) .* b(:,4));
box = double(b(i,:)) + [x1 - 1, y1 - 1, 0, 0];
end
