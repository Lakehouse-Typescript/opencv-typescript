# Feature guide

[Project overview](README.md) · [Quick start](README.md#quick-start) · [CLI](README.md#command-line) · [Guide](GUIDE.md)

[Data model](#data-model) · [Processing](#processing) · [Detection and measurement](#detection-and-measurement) · [Reference checks](#reference-checks)

Version 0.1 focuses on still-image processing and classical computer vision. This independent implementation uses OpenCV function names and numeric constants with TypeScript return values. The [OpenCV 4.x documentation](https://docs.opencv.org/4.x/d7/dbd/group__imgproc.html) and reference comparisons guide the behavior.

## Data model

- Use `new Mat(rows, cols, type, fill)`, `Mat.zeros`, `Mat.ones`, `Mat.eye`, or `matFromArray(rows, cols, type, values)`. The constructor defaults to `CV_8UC1`. A numeric fill applies to every channel. An array provides one value per channel.
- Depths include `CV_8U`, `CV_8S`, `CV_16U`, `CV_16S`, `CV_32S`, `CV_32F`, and `CV_64F`. Combine them with a channel count using constants like `CV_8UC3` or functions like `CV_32FC(2)`.
- `at(row, col, channel)` reads one sample. `pixel(row, col)` returns a channel array. `data` exposes the backing typed array. Integer writes through `set`, `setTo` and `convertTo` round and saturate. Direct array writes use JavaScript typed-array conversion.
- `Point`, `Size` and `Rect` accept structural objects. Sizes use `{ width, height }`. Rectangles use `{ x, y, width, height }`. Coordinates start at the top left.
- `imdecode(bytes, mode, { maxPixels })` defaults to 8-bit BGR and a 64 million pixel budget. `IMREAD_GRAYSCALE` selects one channel. `IMREAD_COLOR_RGB` selects RGB. `IMREAD_UNCHANGED` preserves PNG depth and alpha, and grayscale JPEG channels. Decoding uses stored pixel orientation.
- `imencode(extension, image, options)` supports 8-bit grayscale, BGR and BGRA input, plus 16-bit unsigned PNG. JPEG stores color or grayscale and accepts `quality` from 1 to 100. The Node entry adds async `imread` and `imwrite`.

## Processing

| Task                    | API and conventions                                                                                                                                                                                                                            |
| ----------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Channels and arithmetic | `extractChannel`, `split`, `merge`, `add`, `subtract`, `multiply`, `divide`, `absdiff`, `addWeighted`, `convertScaleAbs`, `LUT`                                                                                                                |
| Masks                   | `inRange` includes both endpoints. `bitwise_and`, `bitwise_or`, `bitwise_xor` and `bitwise_not` operate on byte images. Masks are `CV_8UC1` with matching rows and columns                                                                     |
| Statistics              | `mean`, `meanStdDev`, `countNonZero`, `findNonZero`, `minMaxLoc`, `norm`, `normalize`, `integral`, `calcHist`, `equalizeHist`. Histogram ranges include the lower endpoint and exclude the upper endpoint                                      |
| Color                   | `cvtColor` converts BGR, RGB, BGRA, RGBA and gray for 8U, 16U and 32F. Byte HSV uses hue in 0–179 and saturation and value in 0–255                                                                                                            |
| Borders                 | `copyMakeBorder` supports constant, replicate, wrap, reflect and reflect-101. The default for linear filters is reflect-101                                                                                                                    |
| Filtering               | `filter2D` uses centered correlation. `sepFilter2D`, `boxFilter`, `blur`, `GaussianBlur`, `getGaussianKernel`, `medianBlur` accept single or multi-channel images. A scalar kernel size chooses a square                                       |
| Gradients               | `Sobel`, `Scharr`, `Laplacian`. Use `CV_16S` or floating-point output for signed gradients, and `-1` to keep source depth                                                                                                                      |
| Thresholding            | `threshold` returns `{ threshold, dst }`. Choose binary, inverse binary, truncate, to-zero or inverse to-zero. Add `THRESH_OTSU` for 8U or 16U grayscale. `adaptiveThreshold` supports mean and Gaussian neighborhoods for 8-bit grayscale     |
| Morphology              | `getStructuringElement` creates rectangles, ellipses, diamonds and crosses. `erode`, `dilate` and `morphologyEx` use centered kernels with neutral borders. Operations include opening, closing, gradient, top hat and black hat               |
| Geometry                | `resize(src, size, interpolation)` supports nearest, linear, cubic and area sampling. `flip`, `transpose` and `rotate` permute pixels. `warpAffine` and `warpPerspective` support nearest, linear and cubic sampling with configurable borders |
| Mapping                 | `getRotationMatrix2D` uses degrees. `getAffineTransform` fits three point pairs, `getPerspectiveTransform` fits four. Use `invertAffineTransform` and `perspectiveTransform` to work with the resulting matrices                               |
| Drawing                 | `line`, `rectangle`, `circle`, `polylines`, `fillPoly` and `drawContours` modify and return the image. Rectangle corners are inclusive. Use `FILLED` for solid shapes                                                                          |

## Detection and measurement

- `Canny` accepts 8-bit images, low and high thresholds, Sobel apertures 3, 5 or 7, and the optional L2 gradient flag. It returns a binary edge image.
- `connectedComponentsWithStats` returns `{ count, labels, stats, centroids }` in raster discovery order. Row zero represents the background. Use `CC_STAT_AREA` for foreground pixel counts. Both component APIs accept 4 or 8 neighbors.
- `findContours` returns `{ contours, hierarchy }`. Contours are arrays of pixel-center points. Each hierarchy entry holds the next sibling, previous sibling, first child and parent indices. A value of `-1` ends a link. Choose external, list, two-level or tree retrieval, and full or simplified chains.
- `boundingRect`, `arcLength`, `contourArea`, `moments`, `pointPolygonTest`, `convexHull` and `approxPolyDP` measure and simplify shapes. A filled 10 × 10 square has 100 foreground pixels and a contour area of 81 square units.
- `matchTemplate` evaluates the six squared-difference, correlation and correlation-coefficient methods for matching 8U or 32F images. Use `minMaxLoc` on the response. The minimum wins for squared differences and the maximum wins for correlations. The reported point is the patch's top left. Direct window evaluation works best with small templates or cropped search regions.
- `cornerMinEigenVal`, `cornerHarris` and `goodFeaturesToTrack` locate corners. `HoughLines` returns `{ rho, theta, votes }` sorted by vote count. Theta is the angle of the line normal in radians.

## Reference checks

The optional suite generates the same input for each implementation. It compares 39 outputs on six images from a single pixel to 79 × 52, plus four contour retrieval modes on 100 seeded binary masks. A separate grid checks 35 area resizes and 63 affine transforms, including mixed-axis scaling and half-pixel shifts.

Contour coordinates, ordering, hierarchy and most pixel arrays use exact comparisons. Linear and cubic resize allow one intensity level. Corner responses allow an absolute error of `1e-6` and normalized template scores allow `5e-6`. The Python fixture uses one OpenCV thread for repeatability.

For nearest-neighbor `warpAffine`, a translation of +1 along x moves the image one pixel to the right. Add `WARP_INVERSE_MAP` to shift it left. This follows OpenCV 4.12.0 across pixel types, including `CV_64F` and `CV_16UC4` with constant or replicated borders. The OpenCV 4.13.0 Python build can reverse the shift for those combinations.

The local tests also cover typed consumers, invalid input, PNG and JPEG round trips, the CLI and the inspection example. Browser and package checks run separately with the commands in the [README](README.md).
