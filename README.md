# OpenCV TypeScript — Image processing and computer vision

Detect edges, measure contours and locate objects in Node.js or a browser. This independent OpenCV-style library uses typed arrays for pixels and supports PNG, JPEG and browser canvas data.

Node.js 20+ · [Quick start](#quick-start) · [Features](https://github.com/Lakehouse-Typescript/opencv-typescript/blob/main/FEATURES.md) · [Guide](https://github.com/Lakehouse-Typescript/opencv-typescript/blob/main/GUIDE.md) · [Ecosystem](https://github.com/Lakehouse-Typescript/lakehouse-ecosystem-docs) · [Apache 2.0](LICENSE)

<a id="try-it-locally"></a>

## Quick start

From the project directory, build the package and run a visual inspection.

```sh
npm ci
npm run demo
node dist/cli.js info detections.png
node dist/cli.js edges detections.png edges.png 50 150
```

The [demo](examples/detect.mjs) generates six parts, separates them from the background with Otsu thresholding, then checks each outer contour for a child. Green boxes mark five drilled parts. The red box identifies the solid blank.

![Six parts with five green boxes around drilled parts and one red box around a solid blank](examples/detections.png)

Run `npm pack` to create a local archive. Install it in another project with `npm install /path/to/opencv-typescript-0.1.0.tgz`.

## Measure a row of pixels

Save this as `average.mjs` in the built checkout and run `node average.mjs`. A five-pixel box filter averages the samples to produce `2.4` at the center.

```ts
import cv from "opencv-typescript"

const line = cv.matFromArray(1, 5, cv.CV_8U, [0, 0, 12, 0, 0])
const averages = cv.boxFilter(line, cv.CV_64F, { width: 5, height: 1 })
console.log(averages.at(0, 2).toFixed(1)) // 2.4
```

[Object detection](GUIDE.md#find-objects-in-a-photo) · [Pixel buffers](GUIDE.md#work-with-pixels) · [Browser canvas](GUIDE.md#process-a-browser-canvas) · [CLI](GUIDE.md#command-line)

For [local checks](GUIDE.md#development), run `npm run test:browser` and `npm run test:package` from the checkout.
