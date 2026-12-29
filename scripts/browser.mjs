import { execFileSync } from "node:child_process"
import { mkdtempSync, rmSync, writeFileSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { pathToFileURL } from "node:url"
import { buildSync } from "esbuild"
import assert from "node:assert/strict"

const dir = mkdtempSync(join(tmpdir(), "opencv-browser-"))
try {
  const html = join(dir, "index.html")
  writeFileSync(
    html,
    '<!doctype html><meta charset="utf-8"><title>Canvas smoke test</title><body><script src="canvas.js"></script>',
  )
  buildSync({
    platform: "browser",
    bundle: true,
    format: "iife",
    outfile: join(dir, "canvas.js"),
    stdin: {
      resolveDir: process.cwd(),
      contents: `
    import cv from "opencv-typescript"
    try {
      const canvas=document.createElement("canvas")
      canvas.width=40
      canvas.height=30
      const ctx=canvas.getContext("2d")
      ctx.fillStyle="#ef3c24"
      ctx.fillRect(8,5,20,10)
      const pixelsIn=ctx.getImageData(0,0,40,30)
      const input=cv.fromImageData(pixelsIn)
      const alpha=cv.extractChannel(pixelsIn,3)
      if(cv.countNonZero(alpha)!==200 || cv.norm(alpha,cv.extractChannel(input,3),cv.NORM_INF)!==0)
        throw Error("Canvas alpha")
      if(input.pixel(5,8).join()!=="36,60,239,255") throw Error("BGR conversion")
      const restored=cv.imdecode(cv.imencode(".png",input),cv.IMREAD_UNCHANGED)
      if(cv.norm(restored,input,cv.NORM_INF)!==0) throw Error("PNG round trip")
      const jpeg=cv.imdecode(cv.imencode("jpg",input))
      if(jpeg.cols!==40 || jpeg.rows!==30) throw Error("JPEG size")
      const edges=cv.Canny(cv.cvtColor(restored,cv.COLOR_BGRA2GRAY),10,40)
      const {data,width,height}=cv.toImageData(edges)
      ctx.putImageData(new ImageData(data,width,height),0,0)
      const pixels=ctx.getImageData(0,0,width,height).data
      const count=pixels.filter((v,i)=>i%4===0 && v===255).length
      if(count!==56 || cv.findContours(edges,cv.RETR_EXTERNAL).contours.length!==1) throw Error("Edges "+count)
      document.body.textContent="PASS canvas"
    } catch(e) {document.body.textContent=e.message}
    `,
    },
  })
  const dom = execFileSync(
    process.env.CHROME || "google-chrome",
    [
      "--headless",
      "--disable-gpu",
      "--no-first-run",
      "--disable-background-networking",
      "--user-data-dir=" + join(dir, "chrome"),
      "--dump-dom",
      pathToFileURL(html).href,
    ],
    { encoding: "utf8", stdio: ["ignore", "pipe", "pipe"], timeout: 30000 },
  )
  assert.match(dom, /<body>PASS canvas<\/body>/)
  console.log("Chrome canvas, PNG, JPEG, Canny and contour checks passed")
} finally {
  rmSync(dir, { recursive: true, force: true, maxRetries: 3 })
}
