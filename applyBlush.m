function out = applyBlush(img, face, color, strength)
% Apply soft Gaussian blush to cheek reference points.
% Restrict the effect to a smoothed YCbCr skin mask.
[H, W, ~] = size(img);
[X, Y] = meshgrid(1:W, 1:H);
sigma = 0.07 * face.box(3);
alpha = zeros(H, W);
for p = {face.points.leftCheek, face.points.rightCheek}
    q = p{1};
    alpha = max(alpha, exp(-((X - q(1)).^2 + (Y - q(2)).^2) / (2 * sigma^2)));
end
skin = gaussianBlur(double(skinMask(img)), 3);
alpha = alpha .* skin * strength;
colorLayer = repmat(reshape(color, 1, 1, 3), H, W);
out = img .* (1 - alpha) + colorLayer .* alpha;
end
