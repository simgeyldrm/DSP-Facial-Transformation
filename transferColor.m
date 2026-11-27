function out = transferColor(img, alpha, color, textureStrength)
if nargin < 4, textureStrength = 1; end
out = img;
total = sum(alpha(:));
if total < 1, return; end
for c = 1:3
    channel = img(:,:,c);
    average = sum(channel(:) .* alpha(:)) / total;
    target = (channel - average) * textureStrength + color(c);
    out(:,:,c) = (1 - alpha) .* channel + alpha .* target;
end
out = min(max(out, 0), 1);
end
