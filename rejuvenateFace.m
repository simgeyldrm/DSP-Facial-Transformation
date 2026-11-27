function out = rejuvenateFace(img, face, amount)
[H, W, ~] = size(img);
x = face.box(1); y = face.box(2); w = face.box(3); h = face.box(4);

faceArea = ellipseMask(H, W, [x + 0.5*w, y + 0.5*h], [0.48*w, 0.62*h]);
skin = gaussianBlur(double(skinMask(img) & faceArea), 3);
a = skin * (0.85 * amount);

base = gaussianBlur(img, 0.010 * w);
detail = img - base;
smoothImage = base + 0.35 * detail;
out = img .* (1 - a) + smoothImage .* a;
out = min(1, out + 0.04 * amount * a);

settings.eyeSize = 0.4 * amount;
settings.faceSlim = 0.4 * amount;
out = transformFace(out, face, settings);
end
