#!/usr/bin/env node
import { createRequire } from "node:module"
import { imread, imwrite } from "./node.js"
import { cvtColor, COLOR_BGR2GRAY } from "./color.js"
import { IMREAD_UNCHANGED } from "./codecs.js"
import { Canny } from "./edges.js"
import { threshold, THRESH_OTSU, THRESH_BINARY } from "./threshold.js"
import { resize } from "./geometry.js"
import { findContours, RETR_EXTERNAL } from "./components.js"
import { boundingRect, contourArea } from "./shape.js"
import { rectangle } from "./drawing.js"
import { integer } from "./mat.js"

const usage = `Usage:
  opencv-ts info INPUT
  opencv-ts gray INPUT OUTPUT
  opencv-ts edges INPUT OUTPUT [LOW HIGH]
  opencv-ts threshold INPUT OUTPUT [VALUE]
  opencv-ts resize INPUT OUTPUT WIDTH HEIGHT
  opencv-ts detect INPUT OUTPUT [MIN_AREA]

  -h, --help  Show this help
  --version   Print the installed version

Example:
  opencv-ts edges photo.jpg edges.png 50 150

Read and write PNG or JPEG files. Edges default to 50 and 150.
Threshold defaults to Otsu. Detect finds bright external contours
above an optional minimum area and prints their boxes as JSON.`

async function main(args: string[]) {
  const [op, input, output, a, b] = args
  if (!op || op === "--help" || op === "-h") {
    console.log(usage)
    return
  }
  if (op === "--version" && args.length === 1)
    return console.log(createRequire(import.meta.url)("../package.json").version)
  const counts: Record<string, number[]> = {
    info: [2],
    gray: [3],
    edges: [3, 5],
    threshold: [3, 4],
    resize: [5],
    detect: [3, 4],
  }
  if (!Object.hasOwn(counts, op)) throw new Error(`Unknown command '${op}'. Run opencv-ts --help for usage.`)
  if (!counts[op].includes(args.length)) throw new Error(usage)
  if (op === "info") {
    const img = await imread(input, IMREAD_UNCHANGED)
    console.log(
      JSON.stringify({ ...img.size(), channels: img.channels(), depth: img.data.BYTES_PER_ELEMENT * 8 }),
    )
    return
  }
  const img = await imread(input)
  if (op === "resize") {
    await imwrite(output, resize(img, { width: Number(a), height: Number(b) }))
    return
  }
  const gray = cvtColor(img, COLOR_BGR2GRAY)
  if (op === "gray") return imwrite(output, gray)
  if (op === "edges") return imwrite(output, Canny(gray, Number(a ?? 50), Number(b ?? 150)))
  if (op === "threshold") {
    const result = threshold(gray, Number(a ?? 0), 255, a === undefined ? THRESH_OTSU : THRESH_BINARY)
    return imwrite(output, result.dst)
  }
  const minimum = integer(Number(a ?? 1), "minimum area")
  const mask = threshold(gray, 0, 255, THRESH_OTSU).dst
  const { contours } = findContours(mask, RETR_EXTERNAL)
  const boxes = contours
    .map((path) => ({ ...boundingRect(path), area: contourArea(path) }))
    .filter((box) => box.area >= minimum)
  for (const { x, y, width, height } of boxes)
    rectangle(img, { x, y }, { x: x + width - 1, y: y + height - 1 }, [55, 219, 96], 2)
  await imwrite(output, img)
  console.log(JSON.stringify(boxes))
}
main(process.argv.slice(2)).catch((error: unknown) => {
  console.error("opencv-ts: " + (error instanceof Error ? error.message : String(error)))
  process.exitCode = 1
})
