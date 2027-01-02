# OpenCV TypeScript - Detect edges, trace contours and match image templates

Spot objects in an image by tracing edges and measuring contours. This independent OpenCV-style library uses typed arrays for pixels and works with PNG, JPEG and canvas data in Node.js or a browser.

Node.js 20+ · [Quick start](#quick-start) · [Install from source](#install-from-source) · [CLI](#command-line) · [Features](https://github.com/Lakehouse-Typescript/opencv-typescript/blob/main/FEATURES.md) · [Guide](https://github.com/Lakehouse-Typescript/opencv-typescript/blob/main/GUIDE.md) · [Ecosystem](https://github.com/Lakehouse-Typescript/lakehouse-ecosystem-docs) · [Apache 2.0](LICENSE)

<a id="try-it-locally"></a>

## Quick start

Which of the six parts is solid? From the repository root, build the package and generate the inspection image and edge map.

```sh
npm ci
npm run demo
node dist/cli.js info detections.png
node dist/cli.js edges detections.png edges.png 50 150
```

In `detections.png`, green boxes mark the five drilled parts. The red box marks the solid blank. Open `edges.png` to compare their outlines.

The [demo](examples/detect.mjs) uses Otsu thresholding to separate each part from the background. A second contour inside the outline marks a hole.

![Six parts with five green boxes around drilled parts and one red box around a solid blank](examples/detections.png)

[Install from source](#install-from-source) to use this checkout in another project.

## Measure a row of pixels

Save this as `average.mjs` in the same directory and run `node average.mjs`. At the center, the five-pixel box filter averages four zeros and a `12`, giving `2.4`.

```ts
import cv from "opencv-typescript"

const line = cv.matFromArray(1, 5, cv.CV_8U, [0, 0, 12, 0, 0])
const averages = cv.boxFilter(line, cv.CV_64F, { width: 5, height: 1 })
console.log(averages.at(0, 2).toFixed(1)) // 2.4
```

[Object detection](GUIDE.md#find-objects-in-a-photo) · [Pixel buffers](GUIDE.md#work-with-pixels) · [Browser canvas](GUIDE.md#process-a-browser-canvas) · [CLI](GUIDE.md#command-line)

For [local checks](GUIDE.md#development), run `npm run test:browser` and `npm run test:package` from the checkout.

## Command line

After `npm run build`, use `node dist/cli.js --help` for options or `node dist/cli.js --version` to check the version. The installed command is `opencv-ts`.

After the demo, run `node dist/cli.js info edges.png`. Compare the dimensions with `detections.png`. The [pixel exchange example](https://github.com/Lakehouse-Typescript/lakehouse-ecosystem-docs/blob/main/docs/guides/independent-packages.md#exchange-rgba-frames) checks that another tool reads the same RGBA values.

## Install from source

### Run the local CLI

After `npm install` and `npm run build` in the repository root, use these commands to see the options and version for `opencv-ts`.

```sh
npm run --silent cli -- --help
npm run --silent cli -- --version
```

### Test the npm archive

Pack the checkout and install the archive in a temporary project. The final command prints the version of `opencv-ts` from that project.

```sh
npm install
app=$(mktemp -d)
npm pack --silent --pack-destination "$app"
npm --prefix "$app" install "$app"/*.tgz
"$app/node_modules/.bin/opencv-ts" --version
```
