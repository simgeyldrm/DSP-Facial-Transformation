function [out, alpha] = applyLipstick(img, face, color, strength)
% Detect lips and apply a texture-preserving color transfer (FR8).
% 1. Compute (R-G)/(R+G) inside a mouth ellipse, then normalize.
% 2. Find the Otsu threshold maximizing between-class variance.
% 3. Keep large components, apply morphology and complete the convex hull.
% 4. Use an approximate ellipse if detection fails; soften mask edges.
% The local otsuThreshold function exposes the histogram method step by step.
[H, W, ~] = size(img);
a = face.mouth;
m = face.points.mouthCenter;
ellipse = ellipseMask(H, W, m, [0.5*a(3), 0.38*a(4)]);

R = img(:,:,1);  G = img(:,:,2);
colorMap = (R - G) ./ (R + G + eps);
colorMap = gaussianBlur(colorMap, 1.5);
values = colorMap(ellipse);
colorMap = (colorMap - min(values)) / (max(values) - min(values) + eps);
threshold = otsuThreshold(colorMap(ellipse));
lips = ellipse & (colorMap > threshold);

[labels, count] = bwlabel(lips);
if count > 0
    areas = zeros(1, count);
    for i = 1:count, areas(i) = sum(labels(:) == i); end
    lips = ismember(labels, find(areas >= 0.15 * max(areas)));
end
lips = imopen(lips, strel('disk', 2, 0));
lips = imclose(lips, strel('disk', 3, 0));
[py, px] = find(lips);
if numel(px) > 10
    hull = convhull(px, py);
    lips = poly2mask(px(hull), py(hull), H, W);
end

if sum(lips(:)) < 0.1 * sum(ellipse(:))
    lips = ellipseMask(H, W, m, [0.42*a(3), 0.3*a(4)]);
end

alpha = gaussianBlur(double(lips), 1 + 0.015*a(3)) * strength;
out = transferColor(img, alpha, color, 1.0);
end

function threshold = otsuThreshold(v)
v = v(:);
box = min(256, floor(v * 256) + 1);
histogram = accumarray(box, 1, [256 1]);
p = histogram / sum(histogram);
levels = ((1:256)' - 0.5) / 256;
w0 = cumsum(p);
m0 = cumsum(p .* levels);
mT = m0(end);
betweenVariance = (mT * w0 - m0).^2 ./ (w0 .* (1 - w0) + eps);
[~, k] = max(betweenVariance);
threshold = levels(k);
end
