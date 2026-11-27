function [out, alpha] = recolorHair(img, face, color, strength)
% Recolor estimated hair while retaining relative brightness (FR10).
% Blend target RGB color scaled by hair luminance into the original image.
alpha = hairMask(img, face) * strength;
out = img;
total = sum(alpha(:));
if total < 1, return; end
L = mean(img, 3);
meanL = sum(L(:) .* alpha(:)) / total;
ratio = min((L / meanL) .^ 0.8, 1.6);
for c = 1:3
    target = min(1, color(c) * ratio);
    out(:,:,c) = (1 - alpha) .* img(:,:,c) + alpha .* target;
end
end
