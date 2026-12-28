"""Generate deterministic samples using the optional Python OpenCV installation."""
import json
import cv2 as cv
import numpy as np

cv.setNumThreads(1)
rng = np.random.default_rng(1203)


def pixels(image):
    return image.reshape(-1).tolist()


def sample(h, w):
    bgr = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
    src = cv.cvtColor(bgr, cv.COLOR_BGR2GRAY)
    otsu, mask = cv.threshold(src, 0, 255, cv.THRESH_OTSU)
    cross = cv.getStructuringElement(cv.MORPH_CROSS, (3, 3))
    affine = np.array([[1, 0, 2.5], [0, 1, -1.25]], dtype=np.float64)
    shear = np.array([[1.45, 0.35, -0.38], [-0.4, 0.89, 2.675]], dtype=np.float64)
    gray16 = src.astype(np.uint16) * 257
    proj = np.array([[1, 0.2, 1], [0.3, 1, 2], [0.002, 0.01, 1]], dtype=np.float64)
    values = {
        "rotate": cv.rotate(bgr, cv.ROTATE_90_CLOCKWISE),
        "resizeNearest": cv.resize(src, (17, 13), interpolation=cv.INTER_NEAREST),
        "resizeLinear": cv.resize(src, (17, 13), interpolation=cv.INTER_LINEAR),
        "resizeCubic": cv.resize(src, (17, 13), interpolation=cv.INTER_CUBIC),
        "areaColor": cv.resize(bgr, (17, 13), interpolation=cv.INTER_AREA),
        "area16": cv.resize(gray16, (17, 13), interpolation=cv.INTER_AREA),
        "warp": cv.warpAffine(src, affine, (w, h)),
        "warp16": cv.warpAffine(gray16, shear, (w, h), flags=cv.INTER_LINEAR),
        "warpCubic16": cv.warpAffine(gray16, shear, (w, h), flags=cv.INTER_CUBIC, borderMode=cv.BORDER_REFLECT_101),
        "perspective": cv.warpPerspective(src, proj, (w, h)),
        "eigen": cv.cornerMinEigenVal(src, 3),
        "harris": cv.cornerHarris(src, 3, 3, 0.04),
        "labels4": cv.connectedComponentsWithAlgorithm(mask, 4, cv.CV_32S, cv.CCL_SAUF)[1],
        "labels8": cv.connectedComponentsWithAlgorithm(mask, 8, cv.CV_32S, cv.CCL_SAUF)[1],
        "match": cv.matchTemplate(bgr, bgr[:5, :4], cv.TM_CCOEFF_NORMED),
        "gray": src,
        "hsv": cv.cvtColor(bgr, cv.COLOR_BGR2HSV),
        "equalize": cv.equalizeHist(src),
        "blur": cv.blur(bgr, (5, 3)),
        "gaussian": cv.GaussianBlur(src, (5, 5), 0),
        "gaussianSigma": cv.GaussianBlur(src, (7, 5), 1.23, sigmaY=1.8),
        "gaussian16": cv.GaussianBlur(gray16, (11, 11), 2.3),
        "median": cv.medianBlur(bgr, 5),
        "sobel": cv.Sobel(src, cv.CV_16S, 1, 0, ksize=5),
        "scharr": cv.Scharr(src, cv.CV_32F, 0, 1),
        "laplacian": cv.Laplacian(src, cv.CV_16S, ksize=3),
        "canny": cv.Canny(src, 80, 180),
        "cannyColor": cv.Canny(bgr, 140, 300, L2gradient=True),
        "canny5": cv.Canny(src, 260, 750, apertureSize=5),
        "canny7": cv.Canny(src, 1300, 3100, apertureSize=7),
        "otsu": mask,
        "cutoff": np.array([otsu]),
        "adaptive": cv.adaptiveThreshold(src, 255, cv.ADAPTIVE_THRESH_MEAN_C, cv.THRESH_BINARY, 5, 2),
        "adaptiveGaussian": cv.adaptiveThreshold(src, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY_INV, 7, 3),
        "open": cv.morphologyEx(mask, cv.MORPH_OPEN, cross),
        "gradient": cv.morphologyEx(bgr, cv.MORPH_GRADIENT, cross, iterations=2),
        "integral": cv.integral(src),
        "range": cv.inRange(bgr, (30, 25, 80), (180, 245, 200)),
        "reflect": cv.copyMakeBorder(src, 3, 1, 4, 2, cv.BORDER_REFLECT_101),
    }
    return dict(rows=h, cols=w, data=pixels(bgr), expected={k: pixels(v) for k, v in values.items()})


def contours():
    rng = np.random.default_rng(381)
    masks = []
    for i in range(100):
        a = np.uint8(rng.random((13, 17)) < rng.random())
        method = cv.CHAIN_APPROX_NONE if i % 2 else cv.CHAIN_APPROX_SIMPLE
        cases = []
        for mode in (cv.RETR_EXTERNAL, cv.RETR_LIST, cv.RETR_CCOMP, cv.RETR_TREE):
            curves, hierarchy = cv.findContours(a, mode, method)
            cases.append(dict(
                mode=mode,
                points=[curve[:, 0].tolist() for curve in curves],
                hierarchy=hierarchy[0].tolist() if hierarchy is not None else [],
            ))
        masks.append(dict(data=pixels(a), method=method, cases=cases))
    return masks


def geometry():
    src = (np.arange(11 * 13) * 61 % 251).astype(np.uint8).reshape(11, 13)
    areas = []
    for width in (4, 7, 10, 13, 16, 17, 27):
        for height in (4, 7, 11, 15, 23):
            dst = cv.resize(src, (width, height), interpolation=cv.INTER_AREA)
            areas.append(dict(width=width, height=height, expected=pixels(dst)))
    warps = []
    for method in (cv.INTER_NEAREST, cv.INTER_LINEAR, cv.INTER_CUBIC):
        for shift in (0, 0.5, -0.5, 1.5, -1.5, 0.37, 1.015625):
            for scale in (1, 1.1, 1.3):
                m = np.array([[scale, 0, shift], [0, scale, -shift]], dtype=np.float64)
                dst = cv.warpAffine(src, m, (13, 11), flags=method)
                warps.append(dict(matrix=pixels(m), method=method, expected=pixels(dst)))
    return dict(rows=11, cols=13, data=pixels(src), areas=areas, warps=warps)


print(json.dumps(dict(
    contours=contours(),
    geometry=geometry(),
    version=cv.__version__,
    samples=[sample(h, w) for h, w in [(1, 1), (2, 3), (19, 1), (9, 11), (41, 37), (52, 79)]],
)))
