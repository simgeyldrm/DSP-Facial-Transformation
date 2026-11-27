function s = qualityMetrics(original, processed, face)
% Measure changed-pixel ratio, PSNR, face SSIM and face correlation (FR15).
% changedPixelRatio: pixels with any channel difference > 0.03, in [0,1].
% SSIM and correlation describe image similarity, NOT biometric identity.
% Return NaN for SSIM if the toolbox function is unavailable.
difference = abs(original - processed);
s.changedPixelRatio = mean(reshape(max(difference, [], 3) > 0.03, [], 1));
mse = mean(difference(:).^2);
s.PSNR = 10 * log10(1 / max(mse, 1e-12));

a = rgb2gray(cropRegion(original, face.box));
b = rgb2gray(cropRegion(processed, face.box));
s.faceCorrelation = corr2(a, b);
try
    s.faceSSIM = ssim(b, a);
catch
    s.faceSSIM = NaN;
end
end
