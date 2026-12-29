import {
  Mat,
  CV_MAKETYPE,
  CV_8U,
  CV_8UC4,
  CV_16U,
  CV_32F,
  check,
  integer,
  requireImage,
  round,
} from "./mat.js"

export const COLOR_BGR2BGRA = 0,
  COLOR_RGB2RGBA = 0,
  COLOR_BGRA2BGR = 1,
  COLOR_RGBA2RGB = 1,
  COLOR_BGR2RGBA = 2,
  COLOR_RGB2BGRA = 2,
  COLOR_RGBA2BGR = 3,
  COLOR_BGRA2RGB = 3,
  COLOR_BGR2RGB = 4,
  COLOR_RGB2BGR = 4,
  COLOR_BGRA2RGBA = 5,
  COLOR_RGBA2BGRA = 5,
  COLOR_BGR2GRAY = 6,
  COLOR_RGB2GRAY = 7,
  COLOR_GRAY2BGR = 8,
  COLOR_GRAY2RGB = 8,
  COLOR_GRAY2BGRA = 9,
  COLOR_GRAY2RGBA = 9,
  COLOR_BGRA2GRAY = 10,
  COLOR_RGBA2GRAY = 11,
  COLOR_BGR2HSV = 40,
  COLOR_RGB2HSV = 41,
  COLOR_HSV2BGR = 54,
  COLOR_HSV2RGB = 55

function hsv(src: Mat, code: number) {
  requireImage(src, 3, CV_8U)
  const out = new Mat(src.rows, src.cols, src.type()),
    rgb = code & 1,
    r = rgb ? 0 : 2,
    b = 2 - r
  for (let i = 0; i < src.data.length; i += 3) {
    if (code === COLOR_BGR2HSV || code === COLOR_RGB2HSV) {
      const red = src.data[i + r],
        green = src.data[i + 1],
        blue = src.data[i + b]
      const v = Math.max(red, green, blue),
        delta = v - Math.min(red, green, blue)
      // Use fixed-point reciprocals to match quantization on 8-bit HSV images.
      const sector = v === red ? green - blue : v === green ? blue - red + 2 * delta : red - green + 4 * delta
      const h = delta ? (sector * round((30 << 12) / delta) + 2048) >> 12 : 0
      out.data[i] = h < 0 ? h + 180 : h
      out.data[i + 1] = v ? (delta * round((255 << 12) / v) + 2048) >> 12 : 0
      out.data[i + 2] = v
    } else {
      const h = src.data[i] / 30,
        s = src.data[i + 1] / 255,
        v = src.data[i + 2]
      const channel = (offset: number) => {
        const k = (h + offset) % 6
        return round(v * (1 - s * Math.max(0, Math.min(k, 4 - k, 1))))
      }
      out.data[i + r] = channel(5)
      out.data[i + 1] = channel(3)
      out.data[i + b] = channel(1)
    }
  }
  return out
}

export function cvtColor(src: Mat, code: number): Mat {
  if ([40, 41, 54, 55].includes(code)) return hsv(src, code)
  requireImage(src)
  check(Number.isInteger(code) && code >= 0 && code <= 11, "Unsupported color conversion")
  const depth = src.depth(),
    n = src.channels(),
    fromGray = code === 8 || code === 9
  check([CV_8U, CV_16U, CV_32F].includes(depth), "Expected 8U, 16U or 32F color data")
  check(fromGray ? n === 1 : n === 3 || n === 4, "Channel count does not match color conversion")
  const toGray = code === 6 || code === 7 || code === 10 || code === 11
  const m = toGray ? 1 : [0, 2, 5, 9].includes(code) ? 4 : 3
  const swap = code >= 2 && code <= 5,
    alpha = depth === CV_8U ? 255 : depth === CV_16U ? 65535 : 1
  const out = new Mat(src.rows, src.cols, CV_MAKETYPE(depth, m))
  for (let i = 0, j = 0; i < src.data.length; i += n, j += m) {
    if (toGray) {
      const r = src.data[i + (code & 1 ? 0 : 2)],
        g = src.data[i + 1],
        b = src.data[i + (code & 1 ? 2 : 0)]
      out.data[j] =
        depth === CV_32F
          ? 0.299 * r + 0.587 * g + 0.114 * b
          : Math.floor((9798 * r + 19235 * g + 3735 * b + 16384) / 32768)
    } else {
      out.data[j] = src.data[i + (swap ? 2 : 0)]
      out.data[j + 1] = src.data[i + (fromGray ? 0 : 1)]
      out.data[j + 2] = src.data[i + (fromGray || swap ? 0 : 2)]
      if (m === 4) out.data[j + 3] = n === 4 ? src.data[i + 3] : alpha
    }
  }
  return out
}

export interface ImageDataLike {
  readonly width: number
  readonly height: number
  readonly data: Uint8ClampedArray | Uint8Array
}
/** Copy one zero-based plane in the source's channel order. ImageData uses RGBA. */
export function extractChannel(src: Mat | ImageDataLike, channel: number): Mat {
  const data = src.data,
    rgba = "width" in src,
    channels = rgba ? 4 : src.channels()
  integer(channel, "channel", 0, channels - 1)
  let out: Mat
  if (rgba) {
    const tag = Object.prototype.toString.call(data)
    check(
      ArrayBuffer.isView(data) && (tag === "[object Uint8Array]" || tag === "[object Uint8ClampedArray]"),
      "Expected unsigned RGBA bytes",
    )
    check(data.length === src.width * src.height * 4, "Expected four RGBA bytes per pixel")
    out = new Mat(src.height, src.width, CV_8U)
    requireImage(out)
  } else {
    requireImage(src)
    if (channels === 1) return src.clone()
    out = new Mat(src.rows, src.cols, src.depth())
  }
  for (let i = channel, j = 0; j < out.data.length; i += channels, j++) out.data[j] = data[i]
  return out
}
/** Convert canvas RGBA pixels to a BGRA matrix. */
export function fromImageData({ width, height, data }: ImageDataLike) {
  check(data.length === width * height * 4, "Expected four RGBA bytes per pixel")
  const out = new Mat(height, width, CV_8UC4)
  requireImage(out)
  for (let i = 0; i < data.length; i += 4) {
    out.data[i] = data[i + 2]
    out.data[i + 1] = data[i + 1]
    out.data[i + 2] = data[i]
    out.data[i + 3] = data[i + 3]
  }
  return out
}
/** Copy unsigned 8- or 16-bit grayscale, BGR or BGRA samples into canvas RGBA8 order. */
export function toImageData(src: Mat) {
  requireImage(src)
  const n = src.channels()
  check(n === 1 || n === 3 || n === 4, "Expected grayscale, BGR or BGRA pixels")
  check(src.depth() === CV_8U || src.depth() === CV_16U, "Expected 8U or 16U pixels")
  // Match the PNG reader's high-byte conversion while reordering the channels.
  const shift = src.depth() === CV_16U ? 8 : 0
  const data = new Uint8ClampedArray(src.rows * src.cols * 4)
  const pixels = src.data
  for (let i = 0, j = 0; i < pixels.length; i += n, j += 4) {
    data[j] = pixels[i + (n === 1 ? 0 : 2)] >>> shift
    data[j + 1] = pixels[i + (n === 1 ? 0 : 1)] >>> shift
    data[j + 2] = pixels[i] >>> shift
    data[j + 3] = n === 4 ? pixels[i + 3] >>> shift : 255
  }
  return { ...src.size(), data }
}
