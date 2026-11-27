function alpha = hairMask(img, face)
% Estimate a soft hair mask using classical color segmentation (FR9).
% 1. Sample hair color immediately above the forehead in YCbCr space.
% 2. Select similar colors; reduce the influence of brightness variations.
% 3. Exclude the corner-estimated background and a face-skin ellipse.
% 4. Clean with morphology and keep components connected to the sample.
% Works best on frontal portraits with visible hair and a distinct background.
% This is not a learned segmentation model or a hairstyle replacement.
[H, W, ~] = size(img);
x = face.box(1); y = face.box(2); w = face.box(3); h = face.box(4);

ycc = rgb2ycbcr(img);
sampleBox = [x + 0.35*w, y - 0.25*h, 0.30*w, 0.12*h];
sample = reshape(cropRegion(ycc, sampleBox), [], 3);
sampleMean = median(sample, 1);
deviation = std(sample, 0, 1) + [0.02 0.003 0.003];

difference = sqrt(0.6 * ((ycc(:,:,1) - sampleMean(1)) / (3*deviation(1))).^2 + ...
                  ((ycc(:,:,2) - sampleMean(2)) / (3*deviation(2))).^2 + ...
                  ((ycc(:,:,3) - sampleMean(3)) / (3*deviation(3))).^2);
candidates = difference < 1.5;

corner = round(0.06 * min(H, W));
background = [reshape(ycc(1:corner, 1:corner, :), [], 3); reshape(ycc(1:corner, end-corner+1:end, :), [], 3)];
backgroundMean = median(background, 1);
backgroundMask = abs(ycc(:,:,1) - backgroundMean(1)) < 0.12 & ...
           abs(ycc(:,:,2) - backgroundMean(2)) < 0.02 & abs(ycc(:,:,3) - backgroundMean(3)) < 0.02;
candidates = candidates & ~backgroundMask;

[X, Y] = meshgrid(1:W, 1:H);
searchArea = X > x - 0.6*w & X < x + 1.6*w & Y > y - 0.8*h & Y < y + 1.9*h;
faceSkin = ellipseMask(H, W, [x + 0.5*w, y + 0.55*h], [0.40*w, 0.55*h]);
candidates = candidates & searchArea & ~faceSkin;

candidates = imopen(candidates, strel('disk', 2, 0));
candidates = imclose(candidates, strel('disk', 6, 0));

seed = false(H, W);
x1 = max(1, round(sampleBox(1))); y1 = max(1, round(sampleBox(2)));
x2 = min(W, round(sampleBox(1) + sampleBox(3))); y2 = min(H, round(sampleBox(2) + sampleBox(4)));
seed(y1:y2, x1:x2) = true;
labels = bwlabel(candidates);
selected = unique(labels(seed & candidates));
selected(selected == 0) = [];
mask = ismember(labels, selected);
mask = imfill(mask, 'holes');
mask = imerode(mask, strel('disk', 2, 0));

alpha = gaussianBlur(double(mask), 2);
end
