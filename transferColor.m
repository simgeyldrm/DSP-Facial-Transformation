function out = transferColor(img, alpha, color, textureStrength)
% Move a region's mean color toward a target while keeping texture.
% img: double RGB image in [0,1]; alpha: weight map in [0,1].
% New color = (pixel - weighted mean) * textureStrength + target color.
% Clamp the blended output to [0,1].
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
