function cropped = cropRegion(img, box)
% Crop an [x y width height] box, clipping its endpoints to the image.
[H, W, ~] = size(img);
x1 = max(1, round(box(1)));             y1 = max(1, round(box(2)));
x2 = min(W, round(box(1) + box(3)));   y2 = min(H, round(box(2) + box(4)));
cropped = img(y1:y2, x1:x2, :);
end
