function out = transformFace(img, face, settings)
% Apply reference-point-based local transformations (FR4, FR6).
% settings.smile: pull mouth corners upward and outward.
% settings.browRaise: move points above each eye upward.
% settings.eyeSize: magnify eye regions.
% settings.faceSlim: move the lower jaw sides inward.
% All settings use 0..1; missing settings are skipped.
out = img;
w = face.box(3);  h = face.box(4);
x = face.box(1);  y = face.box(2);

if isfield(settings, 'smile') && settings.smile > 0
    m = settings.smile;
    r = 0.45 * face.mouth(3);
    out = localWarp(out, face.points.mouthLeft, m * [-0.035*w, -0.06*w], r);
    out = localWarp(out, face.points.mouthRight, m * [ 0.035*w, -0.06*w], r);
end

if isfield(settings, 'browRaise') && settings.browRaise > 0
    m = settings.browRaise;
    for g = {face.leftEye, face.rightEye}
        b = g{1};
        brow = [b(1) + b(3)/2, b(2) - 0.3*b(4)];
        out = localWarp(out, brow, [0, -m * 0.05 * h], 0.7 * b(3));
    end
end

if isfield(settings, 'eyeSize') && settings.eyeSize > 0
    s = 0.25 * settings.eyeSize;
    out = localBulge(out, face.points.leftEye, 0.6 * face.leftEye(3), s);
    out = localBulge(out, face.points.rightEye, 0.6 * face.rightEye(3), s);
end

if isfield(settings, 'faceSlim') && settings.faceSlim > 0
    m = settings.faceSlim;
    out = localWarp(out, [x + 0.12*w, y + 0.80*h], [ m*0.05*w, 0], 0.30*w);
    out = localWarp(out, [x + 0.88*w, y + 0.80*h], [-m*0.05*w, 0], 0.30*w);
end
end
