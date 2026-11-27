function smokeTest()
% Test the processing pipeline without a camera, dialogs or figures.
% Uses the bundled sample and a supplied face box, so Computer Vision
% Toolbox is not needed. Image Processing Toolbox is still required.
% GNU Octave users: load the image package first with pkg load image.
root = fileparts(mfilename('fullpath'));
img = im2double(imread(fullfile(root, 'sample.jpg')));
scale = 800 / max(size(img,1), size(img,2));
img = min(max(imresize(img, scale), 0), 1);
face = detectFace(img, [360 260 510 640] * scale);
catalog = productCatalog();
makeup = applyLipstick(img, face, catalog.lipstick(1).color, 0.85);
makeup = applyEyeshadow(makeup, face, catalog.eyeshadow(1).color, 0.6);
makeup = applyBlush(makeup, face, catalog.blush(1).color, 0.25);
[coloredHair, alpha] = recolorHair(img, face, catalog.hair(1).color, 0.9);
smiling = transformFace(img, face, struct('smile', 0.8));
shaped = transformFace(img, face, struct('browRaise', 0.8, 'eyeSize', 0.6, 'faceSlim', 0.6));
aged = ageFace(img, face, 0.8);
young = rejuvenateFace(img, face, 0.8);
glasses = addGlasses(img, face, catalog.glasses(1).frames, catalog.glasses(1).lens);
results = {img, makeup, coloredHair, smiling, shaped, aged, young, glasses};
names = {'original','makeup','hair_color','smile','shape','aged','young','glasses'};
outputFolder = fullfile(root, 'test_results');
if ~exist(outputFolder, 'dir'), mkdir(outputFolder); end
assert(numel(fieldnames(face.points)) == 10, 'Expected 10 reference points.');
assert(any(alpha(:) > 0.5), 'Sample hair mask should contain hair pixels.');
for i = 1:numel(results)
    result = results{i};
    assert(isequal(size(result), size(img)), 'Output size changed.');
    assert(all(isfinite(result(:))), 'Output contains invalid values.');
    assert(min(result(:)) >= 0 && max(result(:)) <= 1, 'Output is outside [0,1].');
    if i > 1
        metrics = qualityMetrics(img, result, face);
        assert(metrics.changedPixelRatio > 0, 'The effect did not change the photo.');
        assert(isfinite(metrics.PSNR), 'PSNR is invalid.');
        assert(isfinite(metrics.faceCorrelation), 'Face correlation is invalid.');
        fprintf('%-12s Changed: %6.2f%% | PSNR: %6.2f dB | Correlation: %.4f\n', ...
            names{i}, 100 * metrics.changedPixelRatio, metrics.PSNR, metrics.faceCorrelation);
    end
    imwrite(result, fullfile(outputFolder, [names{i} '.png']));
end
same = qualityMetrics(img, img, face);
assert(same.changedPixelRatio == 0, 'An unchanged image must have zero changed pixels.');
assert(abs(same.faceCorrelation - 1) < 1e-10, 'An unchanged face must have unit correlation.');
zeroWarp = localWarp(img, face.points.mouthCenter, [0 0], 50);
assert(max(abs(zeroWarp(:) - img(:))) < 1e-12, 'Zero displacement must not alter the photo.');
fprintf('PASS: eight images exported; all seven effects and basic metric checks passed.\n');
end
