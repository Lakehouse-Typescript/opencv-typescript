import { encode, convertIndexedToRgb, hasPngSignature } from "fast-png"
import { decodeSamples } from "./packed-png.js"
import { decodeJpeg, encodeJpeg } from "@jimp/jpeg-js"
import { Mat, CV_8U, CV_16U, CV_8UC3, CV_MAKETYPE, check, integer, requireImage } from "./mat.js"
import {
  cvtColor,
  COLOR_BGR2GRAY,
  COLOR_GRAY2BGR,
  COLOR_RGB2BGR,
  COLOR_BGRA2RGBA,
  COLOR_BGRA2BGR,
} from "./color.js"

export const IMREAD_UNCHANGED = -1,
  IMREAD_GRAYSCALE = 0,
  IMREAD_COLOR = 1,
  IMREAD_COLOR_BGR = 1,
  IMREAD_COLOR_RGB = 256
export interface DecodeOptions {
  maxPixels?: number
}
export interface EncodeOptions {
  quality?: number
}

function decodePng(bytes: Uint8Array, limit: number) {
  check(bytes.length >= 33, "Truncated PNG header")
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
  check(view.getUint32(12) === 0x49484452, "Expected a PNG IHDR chunk")
  const width = view.getUint32(16),
    height = view.getUint32(20)
  check(width > 0 && height > 0 && width * height <= limit, "PNG dimensions exceed the pixel limit")
  const png = decodeSamples(bytes, view)
  let { channels, data, depth, transparency } = png
  if (png.palette && bytes[25] === 3) {
    data = convertIndexedToRgb(png)
    channels = png.palette[0].length
    depth = 8
  } else if (depth < 8) {
    const unpacked = new Uint8Array(width * height),
      stride = Math.ceil((width * depth) / 8),
      mask = (1 << depth) - 1
    for (let y = 0; y < height; y++)
      for (let x = 0; x < width; x++) {
        const bit = x * depth
        unpacked[y * width + x] =
          (((data[y * stride + (bit >> 3)] >> (8 - depth - (bit & 7))) & mask) * 255) / mask
      }
    if (transparency?.length) transparency = Uint16Array.of((transparency[0] * 255) / mask)
    data = unpacked
    depth = 8
  }
  check(data.length === width * height * channels, "Invalid PNG data length")
  const alpha = channels === 2 || channels === 4 || !!transparency?.length
  const n = alpha ? 4 : channels,
    max = depth === 16 ? 65535 : 255
  const out = new Mat(height, width, CV_MAKETYPE(depth === 16 ? CV_16U : CV_8U, n))
  for (let i = 0, j = 0; i < data.length; i += channels, j += n) {
    const red = data[i],
      green = channels >= 3 ? data[i + 1] : red,
      blue = channels >= 3 ? data[i + 2] : red
    out.data[j] = blue
    if (n >= 3) {
      out.data[j + 1] = green
      out.data[j + 2] = red
    }
    if (alpha) {
      const clear =
        transparency &&
        red === transparency[0] &&
        (channels === 1 || (green === transparency[1] && blue === transparency[2]))
      out.data[j + 3] = channels === 2 || channels === 4 ? data[i + channels - 1] : clear ? 0 : max
    }
  }
  return out
}

// The JPEG codec expands grayscale files to RGB. Read the frame component
// count so IMREAD_UNCHANGED can preserve single-channel input.
function grayscaleJpeg(bytes: Uint8Array) {
  let i = 2
  while (i + 3 < bytes.length && bytes[i] === 255) {
    while (bytes[i] === 255) i++
    const marker = bytes[i++]
    if (marker === 0xda || marker === 0xd9) break
    if (marker === 0x01 || (marker >= 0xd0 && marker <= 0xd7)) continue
    const size = bytes[i] * 256 + bytes[i + 1]
    if (size < 2 || i + size > bytes.length) break
    if (marker >= 0xc0 && marker <= 0xc3) return size >= 8 && bytes[i + 7] === 1
    i += size
  }
  return false
}

export function imdecode(bytes: Uint8Array, flags = IMREAD_COLOR, options: DecodeOptions = {}): Mat {
  const limit = integer(options.maxPixels ?? 64000000, "maxPixels", 1)
  check(
    [IMREAD_COLOR, IMREAD_COLOR_RGB, IMREAD_GRAYSCALE, IMREAD_UNCHANGED].includes(flags),
    "Unsupported image read mode",
  )
  let img: Mat
  if (hasPngSignature(bytes)) img = decodePng(bytes, limit)
  else if (bytes[0] === 255 && bytes[1] === 216) {
    const decoded = decodeJpeg(bytes, {
      formatAsRGBA: false,
      tolerantDecoding: false,
      maxResolutionInMP: limit / 1e6,
    })
    img = cvtColor(Mat.fromArray(decoded.height, decoded.width, CV_8UC3, decoded.data), COLOR_RGB2BGR)
    if (flags === IMREAD_UNCHANGED && grayscaleJpeg(bytes)) return cvtColor(img, COLOR_BGR2GRAY)
  } else throw new RangeError("Expected a PNG or JPEG image")
  if (flags === IMREAD_UNCHANGED) return img
  if (img.depth() === CV_16U) {
    const reduced = new Mat(img.rows, img.cols, CV_MAKETYPE(CV_8U, img.channels()))
    for (let i = 0; i < img.data.length; i++) reduced.data[i] = img.data[i] >>> 8
    img = reduced
  }
  if (flags === IMREAD_GRAYSCALE) return img.channels() === 1 ? img : cvtColor(img, COLOR_BGR2GRAY)
  if (img.channels() === 1) return cvtColor(img, COLOR_GRAY2BGR)
  if (flags === IMREAD_COLOR_RGB) return cvtColor(img, COLOR_RGB2BGR)
  return img.channels() === 3 ? img : cvtColor(img, COLOR_BGRA2BGR)
}

/** Encode a grayscale, BGR or BGRA matrix as PNG or JPEG bytes. */
export function imencode(extension: string, src: Mat, options: EncodeOptions = {}): Uint8Array {
  requireImage(src)
  const format = extension.toLowerCase().replace(/^\./, ""),
    n = src.channels()
  check(["png", "jpg", "jpeg"].includes(format), "Expected .png, .jpg or .jpeg")
  check(n === 1 || n === 3 || n === 4, "Expected grayscale, BGR or BGRA pixels")
  check(
    src.depth() === CV_8U || (src.depth() === CV_16U && format === "png"),
    "Expected 8-bit pixels or 16-bit PNG",
  )
  const data = n === 1 ? src.data : cvtColor(src, n === 4 ? COLOR_BGRA2RGBA : COLOR_RGB2BGR).data
  const size = src.size()
  if (format === "png") {
    check(data instanceof Uint8Array || data instanceof Uint16Array, "Expected unsigned PNG data")
    return encode({ ...size, channels: n, depth: data instanceof Uint16Array ? 16 : 8, data })
  }
  return encodeJpeg({ ...size, data }, { quality: integer(options.quality ?? 95, "quality", 1, 100) })
}
