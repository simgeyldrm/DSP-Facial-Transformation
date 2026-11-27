function out = applyEyeshadow(img, face, color, strength)
% Apply a blurred multiply-blended eyeshadow layer above the eyes (FR8).
% Subtract the eye itself from the eyelid region.
[H, W, ~] = size(img);
[~, Y] = meshgrid(1:W, 1:H);
mask = false(H, W);
for g = {face.leftEye, face.rightEye}
    b = g{1};
    c = [b(1) + b(3)/2, b(2) + b(4)/2];
    eyelid = ellipseMask(H, W, [c(1), c(2) - 0.25*b(4)], [0.55*b(3), 0.55*b(4)]);
    eyeRegion = ellipseMask(H, W, c, [0.42*b(3), 0.28*b(4)]);
    mask = mask | (eyelid & ~eyeRegion & Y < c(2));
end
alpha = gaussianBlur(double(mask), 0.08 * face.leftEye(3)) * strength;
tinted = img .* reshape(color, 1, 1, 3);
out = img .* (1 - alpha) + tinted .* alpha;
end
