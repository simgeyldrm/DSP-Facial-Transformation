% FACIAL TRANSFORMATION AND VIRTUAL TRY-ON - MATLAB DEMO
% Open this folder in MATLAB, then type main or click Run.
% Required: Image Processing Toolbox.
% Optional: Computer Vision Toolbox for detection, USB Webcams support for camera.
% Cancel the image chooser to use sample.jpg. Results are saved as PNG files.
clear; clc; close all;

%% 1) LOAD PHOTO (FR1)
useCamera = false;
if useCamera
    cam = webcam;
    img = snapshot(cam);
    clear cam;
else
    [file, folder] = uigetfile({'*.jpg;*.jpeg;*.png', 'Image files'}, ...
                                'Choose a face photo (Cancel = sample photo)');
    if isequal(file, 0)
        img = imread('sample.jpg');
    else
        img = imread(fullfile(folder, file));
    end
end
img = im2double(img);
if size(img, 3) == 1, img = repmat(img, 1, 1, 3); end

scale = 800 / max(size(img, 1), size(img, 2));
if scale < 1, img = imresize(img, scale); end
img = min(max(img, 0), 1);
original = img;

%% 2) FACE DETECTION AND REFERENCE POINTS (FR2, FR3)
tic;
face = detectFace(img);
times.faceDetection = toc;

figure('Name', 'Face detection and reference points');
imshow(img); hold on;
rectangle('Position', face.box,   'EdgeColor', 'g', 'LineWidth', 2);
rectangle('Position', face.leftEye, 'EdgeColor', 'c');
rectangle('Position', face.rightEye, 'EdgeColor', 'c');
rectangle('Position', face.nose,  'EdgeColor', 'y');
rectangle('Position', face.mouth,   'EdgeColor', 'm');
names = fieldnames(face.points);
for i = 1:numel(names)
    p = face.points.(names{i});
    plot(p(1), p(2), 'r.', 'MarkerSize', 18);
end
title(sprintf('%d face(s) found, %d reference points marked', size(face.allFaces, 1), numel(names)));
hold off;

%% 3) PRODUCT SELECTION (FR12)
catalog = productCatalog();
lipstickIndex = 1;  hairIndex = 1;  shadowIndex = 1;  blushIndex = 1;  glassesIndex = 1;
fprintf('Lipstick: %s | Hair: %s | Eyeshadow: %s | Blush: %s | Glasses: %s\n', ...
    catalog.lipstick(lipstickIndex).name, catalog.hair(hairIndex).name, catalog.eyeshadow(shadowIndex).name, ...
    catalog.blush(blushIndex).name, catalog.glasses(glassesIndex).name);

%% 4) VIRTUAL MAKEUP (FR8)
tic;
makeup = applyLipstick(img, face, catalog.lipstick(lipstickIndex).color, 0.85);
makeup = applyEyeshadow(makeup, face, catalog.eyeshadow(shadowIndex).color, 0.6);
makeup = applyBlush(makeup, face, catalog.blush(blushIndex).color, 0.25);
times.makeup = toc;

%% 5) HAIR COLOR (FR9, FR10)
tic;
[coloredHair, hairAlpha] = recolorHair(img, face, catalog.hair(hairIndex).color, 0.9);
times.hairColor = toc;

%% 6) GEOMETRIC TRANSFORMATION AND EXPRESSION (FR4, FR6)
tic;
settings = struct('smile', 0.8, 'browRaise', 0, 'eyeSize', 0, 'faceSlim', 0);
smiling = transformFace(img, face, settings);
settings = struct('smile', 0, 'browRaise', 0.8, 'eyeSize', 0.6, 'faceSlim', 0.6);
shaped = transformFace(img, face, settings);
times.shape = toc;

%% 7) AGING AND REJUVENATION (FR5)
tic;
aged = ageFace(img, face, 0.8);
young  = rejuvenateFace(img, face, 0.8);
times.aging = toc;

%% 8) ACCESSORY TRY-ON: GLASSES (FR11)
tic;
withGlasses = addGlasses(img, face, catalog.glasses(glassesIndex).frames, catalog.glasses(glassesIndex).lens);
times.glasses = toc;

%% 9) BEFORE / AFTER COMPARISON (FR14)
results = {original, makeup, coloredHair, smiling, shaped, aged, young, withGlasses};
titles = {'Original', 'Makeup', 'Hair color', 'Smile', ...
             'Brows + eyes + slimming', 'Aging', 'Rejuvenation', 'Glasses'};
figure('Name', 'Before / After', 'Position', [50 50 1400 750]);
for i = 1:numel(results)
    subplot(2, 4, i);
    imshow(results{i});
    title(titles{i});
end

figure('Name', 'Hair mask');
imshow(hairAlpha); title('Detected hair region (white)');

%% 10) EXPORT AND QUALITY MEASUREMENTS (FR15)
if ~exist('results', 'dir'), mkdir('results'); end
outputNames = {'original', 'makeup', 'hair_color', 'smile', 'shape', 'aged', 'young', 'glasses'};
fprintf('\n%-22s %10s %10s %10s %12s\n', 'Result', 'Changed%', 'PSNR(dB)', 'Face SSIM', 'Correlation');
for i = 1:numel(results)
    imwrite(results{i}, fullfile('results', [outputNames{i} '.png']));
    if i > 1
        o = qualityMetrics(original, results{i}, face);
        fprintf('%-22s %9.1f%% %10.2f %10.3f %12.3f\n', titles{i}, ...
            100 * o.changedPixelRatio, o.PSNR, o.faceSSIM, o.faceCorrelation);
    end
end
fprintf('\nTimes (seconds): detection %.2f | makeup %.2f | hair %.2f | shape %.2f | aging %.2f | glasses %.2f\n', ...
    times.faceDetection, times.makeup, times.hairColor, times.shape, times.aging, times.glasses);
fprintf('Hair area: %.1f%% of the photo\n', 100 * mean(hairAlpha(:) > 0.5));
fprintf('Results saved in the "results" folder.\n');

% Optional live try-on: liveTryOn(30)

