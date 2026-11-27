function out = addGlasses(img, face, frameColor, lensColor)
% Draw virtual glasses scaled to the distance between eye centers (FR11).
% Circular lenses, a bridge and temples are generated as pixel masks.
[H, W, ~] = size(img);
[X, Y] = meshgrid(1:W, 1:H);
g1 = face.points.leftEye;  g2 = face.points.rightEye;
R = 0.42 * norm(g2 - g1);
t = max(1.5, 0.07 * R);

d1 = hypot(X - g1(1), Y - g1(2));
d2 = hypot(X - g2(1), Y - g2(2));
frames = abs(d1 - R) < t | abs(d2 - R) < t;

angle = 20 * pi / 180;
k1 = g1 + R * [cos(angle), -sin(angle)];
k2 = g2 + R * [-cos(angle), -sin(angle)];
frames = frames | segmentDistance(X, Y, k1, k2) < t;
frames = frames | segmentDistance(X, Y, g1 - [R, 0], [face.box(1), g1(2) - 0.1*R]) < t;
frames = frames | segmentDistance(X, Y, g2 + [R, 0], [face.box(1) + face.box(3), g2(2) - 0.1*R]) < t;

cam = (d1 < R - t) | (d2 < R - t);

frameAlpha = gaussianBlur(double(frames), 0.7);
lensAlpha = gaussianBlur(double(cam), 0.7) * 0.18;

out = img;
for c = 1:3
    channel = out(:,:,c);
    channel = channel .* (1 - lensAlpha) + lensColor(c) * lensAlpha;
    channel = channel .* (1 - frameAlpha) + frameColor(c) * frameAlpha;
    out(:,:,c) = channel;
end
end
