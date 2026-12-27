import { test } from "node:test"
import assert from "node:assert/strict"
import { mkdtemp, rm } from "node:fs/promises"
import { execFileSync, spawnSync } from "node:child_process"
import { tmpdir } from "node:os"
import { join, resolve } from "node:path"
import { encode } from "fast-png"
import cv from "opencv-typescript"
import { imread, imwrite } from "opencv-typescript/node"

test("PNG round trips preserve 8-bit and 16-bit grayscale, BGR and BGRA data", () => {
  for (const depth of [cv.CV_8U, cv.CV_16U])
    for (const n of [1, 3, 4]) {
      const img = new cv.Mat(8, 11, cv.CV_MAKETYPE(depth, n))
      for (let i = 0; i < img.data.length; i++) img.data[i] = 3517 * i
      const original = img.clone(),
        bytes = cv.imencode(".png", img)
      const packet = new Uint8Array(bytes.length + 8)
      packet.set(bytes, 4)
      const decoded = cv.imdecode(packet.subarray(4, -4), cv.IMREAD_UNCHANGED)
      assert.equal(decoded.type(), img.type())
      assert.deepEqual(decoded.data, original.data)
      assert.deepEqual(img.data, original.data)
      assert.equal(cv.imdecode(bytes).type(), cv.CV_8UC3)
      assert.equal(cv.imdecode(bytes, cv.IMREAD_GRAYSCALE).type(), cv.CV_8UC1)
    }
})
test("Adam7 palette rows preserve partial alpha, offsets and chunk checksums", () => {
  const png = Buffer.from(
    "iVBORw0KGgoAAAANSUhEUgAAAAMAAAACAgMAAAGXHb4fAAAADFBMVEUAAAAAVamqAAAAAP9vmYGMAAAAAnRSTlMAVW2SaEMAAAAQSURBVAjXY2hgOMDgwKACAAgsAaVFgoB7AAAAAElFTkSuQmCC",
    "base64",
  )
  const input = Buffer.concat([Buffer.alloc(3), png, Buffer.alloc(2)]).subarray(3, -2)
  const pixels = cv.toImageData(cv.imdecode(input, cv.IMREAD_UNCHANGED)).data
  assert.deepEqual(
    [...pixels],
    [170, 0, 0, 255, 0, 85, 169, 85, 0, 0, 255, 255, 0, 0, 0, 0, 170, 0, 0, 255, 0, 85, 169, 85],
  )
  input[42] ^= 1
  assert.throws(() => cv.imdecode(input, cv.IMREAD_UNCHANGED), /CRC/)
  assert.throws(() => cv.imdecode(png.subarray(0, -12), cv.IMREAD_UNCHANGED))
})
test("four-bit Adam7 grayscale uses per-pass filters and a transparent key", () => {
  // Two IDAT chunks, all five filters and an odd number of samples per row.
  const input = Buffer.from(
    "iVBORw0KGgoAAAANSUhEUgAAABEAAAANBAAAAAHY5QdRAAAAAnRSTlMAD+Ys0KkAAABJSURBVHicJca/CcJAFAfgd396XSBwOIF4pUKWsLUL1lbh2Vm+BQLiBMFLZyHqjXADiMiPDBDsJF2Q4Fd9avnVRKa3RPl1rnLe66wyk5W607GdAAAASklEQVQloqxStxjTRdPIbIDty7oUI9WF69Q4Lcxi0nl2ssIxkevqQpUAPgCeWkSEmflg+hDCw3vfWAHAAFoq14vp8L4fd2rAX/sDAApBr9cL3HIAAAAASUVORK5CYII=",
    "base64",
  )
  const pixels = cv.toImageData(cv.imdecode(input, cv.IMREAD_UNCHANGED)).data
  assert.equal(pixels.length, 17 * 13 * 4)
  for (let i = 0; i < 17 * 13; i++) {
    const sample = (31 * i + 5 * Math.floor(i / 17) + 3) & 15
    const gray = 17 * sample
    assert.deepEqual([...pixels.subarray(4 * i, 4 * i + 4)], [gray, gray, gray, sample === 15 ? 0 : 255])
  }
})
test("16-bit PNG snapshots use the high byte of each unsigned sample", () => {
  for (const [samples, rgba] of [
    [[0x80ff], [128, 128, 128, 255]],
    [
      [0x80ff, 0x0102, 0x00ff],
      [0, 1, 128, 255],
    ],
    [
      [0x80ff, 0x0102, 0x00ff, 0xfeff],
      [0, 1, 128, 254],
    ],
  ]) {
    const src = cv.matFromArray(1, 1, cv.CV_16UC(samples.length), samples)
    const decoded = cv.imdecode(cv.imencode(".png", src), cv.IMREAD_UNCHANGED)
    const snapshot = cv.toImageData(decoded)
    assert.deepEqual(snapshot.data, Uint8ClampedArray.from(rgba))
    snapshot.data.fill(0)
    assert.deepEqual([...decoded.data], samples)
  }
  assert.throws(() => cv.toImageData(new cv.Mat(1, 1, cv.CV_8UC2)))
  assert.throws(() => cv.toImageData(new cv.Mat(1, 1, cv.CV_32F)))
})
test("indexed alpha and packed grayscale PNG samples decode into channel values", () => {
  const palette = encode({
    width: 3,
    height: 1,
    depth: 8,
    channels: 1,
    data: Uint8Array.of(0, 1, 0),
    palette: [
      [0, 20, 40, 0],
      [255, 70, 90, 130],
    ],
  })
  assert.deepEqual(cv.imdecode(palette, -1).pixel(0, 1), [90, 70, 255, 130])
  assert.deepEqual(cv.imdecode(palette, cv.IMREAD_COLOR_RGB).pixel(0, 0), [0, 20, 40])
  const packed = encode({ width: 3, height: 2, depth: 1, channels: 1, data: Uint8Array.of(0xa0, 0x40) })
  assert.deepEqual([...cv.imdecode(packed, -1).data], [255, 0, 255, 0, 255, 0])
  const grayAlpha = encode({ width: 1, height: 1, depth: 8, channels: 2, data: Uint8Array.of(120, 77) })
  assert.deepEqual(cv.imdecode(grayAlpha, -1).pixel(0, 0), [120, 120, 120, 77])
})
test("JPEG handles monochrome and BGR pixels with bounded loss", () => {
  for (const n of [1, 3]) {
    const img = new cv.Mat(13, 17, cv.CV_8UC(n), [45, 124, 231])
    const decoded = cv.imdecode(cv.imencode("jpg", img, { quality: 95 }), cv.IMREAD_UNCHANGED)
    assert.deepEqual(decoded.size(), img.size())
    assert.equal(decoded.channels(), n)
    assert.ok(cv.norm(img, decoded, cv.NORM_INF) <= 3)
  }
})
test("codec errors include format, truncated data, CRC, size and options", () => {
  const img = new cv.Mat(10, 10)
  const bytes = cv.imencode("png", img)
  assert.throws(() => cv.imdecode(Uint8Array.of(1, 2, 3)), /PNG or JPEG/)
  assert.throws(() => cv.imdecode(bytes.slice(0, 18)), /Truncated/)
  assert.throws(() => cv.imdecode(bytes, 1, { maxPixels: 99 }), /limit/)
  assert.throws(() => cv.imdecode(cv.imencode("jpg", img), 1, { maxPixels: 99 }))
  assert.throws(() => cv.imencode(".raw", img), /png/)
  assert.throws(() => cv.imencode(".jpeg", img, { quality: 101 }), /quality/)
  bytes[30] ^= 1
  assert.throws(() => cv.imdecode(bytes), /CRC/i)
})
test("Node file operations and CLI convert, inspect and locate a bright part", async (t) => {
  const cwd = await mkdtemp(join(tmpdir(), "vision-io-"))
  t.after(() => rm(cwd, { recursive: true, force: true }))
  const cli = resolve("dist/cli.js")
  const run = (...args) => execFileSync(process.execPath, [cli, ...args], { cwd, encoding: "utf8" })
  const input = new cv.Mat(18, 24, cv.CV_8UC3)
  cv.rectangle(input, { x: 4, y: 5 }, { x: 13, y: 14 }, [210, 240, 230], cv.FILLED)
  await imwrite(join(cwd, "sample.png"), input)
  assert.deepEqual(JSON.parse(run("info", "sample.png")), { width: 24, height: 18, channels: 3, depth: 8 })
  assert.deepEqual(JSON.parse(run("detect", "sample.png", "marked.png", "10")), [
    { x: 4, y: 5, width: 10, height: 10, area: 81 },
  ])
  assert.deepEqual((await imread(join(cwd, "marked.png"))).pixel(5, 4), [55, 219, 96])
  run("resize", "sample.png", "small.jpg", "6", "4")
  assert.deepEqual((await imread(join(cwd, "small.jpg"))).size(), { width: 6, height: 4 })
  for (const op of ["threshold", "gray", "edges"]) {
    run(op, "sample.png", op + ".png")
    const out = await imread(join(cwd, op + ".png"), cv.IMREAD_UNCHANGED)
    assert.equal(out.channels(), 1)
    assert.ok(cv.countNonZero(out) > 0)
  }
  const failure = spawnSync(process.execPath, [cli, "edges", "sample.png", "out.png", "oops", "200"], {
    cwd,
    encoding: "utf8",
  })
  assert.equal(failure.status, 1)
  assert.match(failure.stderr, /thresholds/)
})
