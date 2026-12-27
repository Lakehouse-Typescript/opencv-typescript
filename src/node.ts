import { readFile, writeFile } from "node:fs/promises"
import { extname } from "node:path"
import { imdecode, imencode, IMREAD_COLOR, type DecodeOptions, type EncodeOptions } from "./codecs.js"
import type { Mat } from "./mat.js"

export async function imread(path: string, flags = IMREAD_COLOR, options?: DecodeOptions): Promise<Mat> {
  return imdecode(await readFile(path), flags, options)
}
export async function imwrite(path: string, image: Mat, options?: EncodeOptions): Promise<void> {
  await writeFile(path, imencode(extname(path), image, options))
}
