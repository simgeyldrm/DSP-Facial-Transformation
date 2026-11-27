function out = ageFace(img, face, amount)
% Create a simple illustrative aging effect, amount in [0,1] (FR5).
% 1. Amplify high-frequency texture in the face area.
% 2. Add soft forehead lines and nasolabial lines.
% 3. Desaturate colors and lighten estimated hair toward gray.
% 4. Move small jaw regions downward using a smooth local warp.
% This is not a trained aging model and does not predict a specific age.
[H, W, ~] = size(img);
x = face.box(1); y = face.box(2); w = face.box(3); h = face.box(4);
[X, Y] = meshgrid(1:W, 1:H);

faceArea = gaussianBlur(double(ellipseMask(H, W, [x + 0.5*w, y + 0.5*h], [0.45*w, 0.6*h])), 0.05*w);

detail = img - gaussianBlur(img, 2);
out = img + faceArea .* detail * (2.5 * amount);

thickness = 0.006 * w;
lines = zeros(H, W);
for i = 0:2
    yy = y + (0.08 + 0.06*i) * h;
    wave = 0.008*w * sin((X - x) / (0.06*w) + 1.7*i);
    extent = exp(-((X - (x + 0.5*w)) / (0.17*w)).^2);
    lines = max(lines, exp(-((Y - yy - wave) / thickness).^2) .* extent);
end
d = segmentDistance(X, Y, [x + 0.40*w, y + 0.63*h], [x + 0.33*w, y + 0.84*h]);
lines = max(lines, exp(-(d / (1.3*thickness)).^2));
d = segmentDistance(X, Y, [x + 0.60*w, y + 0.63*h], [x + 0.67*w, y + 0.84*h]);
lines = max(lines, exp(-(d / (1.3*thickness)).^2));
out = out .* (1 - 0.22 * amount * lines);

gray = mean(out, 3);
out = out * (1 - 0.25*amount) + repmat(gray, 1, 1, 3) * (0.25*amount);
hair = hairMask(img, face) * (0.85 * amount);
grayHair = repmat(min(1, mean(img, 3) * 1.3 + 0.35), 1, 1, 3);
out = out .* (1 - hair) + grayHair .* hair;

out = localWarp(out, [x + 0.20*w, y + 0.85*h], [0, 0.04*h*amount], 0.25*w);
out = localWarp(out, [x + 0.80*w, y + 0.85*h], [0, 0.04*h*amount], 0.25*w);

out = min(max(out, 0), 1);
end
