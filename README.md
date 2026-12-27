# OpenCV TypeScript

Find edges, measure shapes, and locate objects in images with a synchronous TypeScript library for Node.js and browsers. The computer vision algorithms run on typed arrays. PNG and JPEG use [fast-png](https://github.com/image-js/fast-png) and [@jimp/jpeg-js](https://www.npmjs.com/package/@jimp/jpeg-js).

Node.js 20+ · ESM · [Feature guide](FEATURES.md) · [Inspection example](examples/detect.mjs) · [Pixel buffers](#work-with-pixels) · [Browser canvas](#process-a-browser-canvas) · [Apache 2.0](LICENSE)

## Try it locally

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

## Find objects in a photo

This example finds bright objects on a darker background. Use `cv.THRESH_BINARY_INV | cv.THRESH_OTSU` for dark objects on a light background.

```ts
import cv from "opencv-typescript"
import { imread, imwrite } from "opencv-typescript/node"

const photo = await imread("parts.jpg")
const gray = cv.cvtColor(photo, cv.COLOR_BGR2GRAY)
const smooth = cv.GaussianBlur(gray, 5)
const { dst: mask } = cv.threshold(smooth, 0, 255, cv.THRESH_OTSU)
const { contours } = cv.findContours(mask, cv.RETR_EXTERNAL)
const marked = photo.clone()

for (const contour of contours) {
  if (cv.contourArea(contour) < 100) continue
  const { x, y, width, height } = cv.boundingRect(contour)
  cv.rectangle(marked, { x, y }, { x: x + width - 1, y: y + height - 1 }, [0, 220, 90], 2)
}

await imwrite("marked.png", marked)
```

### Choose a smoothing window

Use `blur` for a local average and `GaussianBlur` to give nearby pixels more weight. A rectangular window lets you smooth along one direction. This example averages five horizontal samples in each row and keeps the fractional result.

```ts
import cv from "opencv-typescript"

const line = cv.matFromArray(1, 5, cv.CV_8U, [0, 0, 12, 0, 0])
const averages = cv.boxFilter(line, cv.CV_64F, { width: 5, height: 1 })
console.log(averages.at(0, 2).toFixed(1)) // 2.4
```

Pass `false` as the fourth argument to `boxFilter` for window sums. Use `cv.CV_64F` when a sum can exceed the range of the input pixels.

## Work with pixels

`Mat` stores channels together in row-major order. Use `(row, column)` for pixel access and `{ x, y }` for points. Image operations return new matrices. Drawing, `set`, `setTo`, and direct writes to `data` modify the selected matrix. Both `clone()` and `roi(rect)` make independent copies.

```ts
import { Mat, CV_8UC3, cvtColor, COLOR_BGR2GRAY, imencode } from "opencv-typescript"

const image = new Mat(10, 20, CV_8UC3, [0, 0, 255])
image.set(2, 3, [0, 255, 0])
const gray = cvtColor(image, COLOR_BGR2GRAY)
console.log(gray.at(2, 3)) // 150
const png = imencode(".png", gray)
```

## Process a browser canvas

Bundle the root entry with your application. Canvas helpers convert RGBA pixels to BGRA and back. In-memory codecs also work with `Uint8Array` data from a file input or a fetch response.

`cv.fromImageData` accepts a packed `{ width, height, data }` snapshot from a browser, Skia, ImageMagick or FFmpeg. Both conversion directions give the caller independent pixels, including the alpha channel.

```ts
import cv from "opencv-typescript"

export function showEdges(ctx: CanvasRenderingContext2D) {
  const { width, height } = ctx.canvas
  const input = cv.fromImageData(ctx.getImageData(0, 0, width, height))
  const gray = cv.cvtColor(input, cv.COLOR_BGRA2GRAY)
  const edges = cv.Canny(cv.GaussianBlur(gray, 3), 50, 150)
  const output = cv.toImageData(edges)
  ctx.putImageData(new ImageData(output.data, width, height), 0, 0)
}
```

`IMREAD_UNCHANGED` expands interlaced PNG palettes and preserves their alpha values.
For a 16-bit PNG, keep the original precision in a matrix and create an 8-bit
preview for the canvas. The preview uses the high byte of each sample, including
alpha. Use the original matrix when saving the full-precision PNG.

```ts
import cv from "opencv-typescript"

export function previewPng(ctx: CanvasRenderingContext2D, bytes: Uint8Array) {
  const full = cv.imdecode(bytes, cv.IMREAD_UNCHANGED)
  const preview = cv.toImageData(full)
  ctx.putImageData(new ImageData(preview.data, preview.width, preview.height), 0, 0)
  return cv.imencode(".png", full)
}
```

## Command line

The installed `opencv-ts` command reads PNG and JPEG files. Use `--help` for arguments. The following examples start with the included demo image.

```sh
opencv-ts info examples/detections.png
opencv-ts gray examples/detections.png gray.png
opencv-ts threshold gray.png mask.png
opencv-ts edges gray.png edges.png 50 150
opencv-ts resize examples/detections.png small.jpg 204 136
opencv-ts detect examples/detections.png marked.png 100
```

`info` prints dimensions, channel count and bit depth. `detect` uses Otsu thresholding, draws boxes around bright external contours, and prints JSON with each box and its contour area. For a fixed threshold, append the desired value to the `threshold` command.

## Development

| Command                | What it checks                                                                                   |
| ---------------------- | ------------------------------------------------------------------------------------------------ |
| `npm test`             | Strict build, TypeScript consumer, algorithms, codecs and CLI                                    |
| `npm run test:package` | Install a fresh archive, compile a consumer, run the demo and CLI, bundle for the browser        |
| `npm run test:browser` | Canvas, image codecs and edge detection in headless Chrome. Set `CHROME` to choose an executable |
| `npm run test:parity`  | Compare generated inputs with a local Python OpenCV installation                                 |

The optional reference suite uses Python, NumPy and OpenCV. To reproduce the comparison environment from the project directory, run the following commands.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install opencv-python-headless==4.13.0.92
PYTHON=.venv/bin/python npm run test:parity
```

See the [feature guide](FEATURES.md) for API conventions, algorithms, and comparison tolerances.
