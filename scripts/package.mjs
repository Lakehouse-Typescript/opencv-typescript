import { execFileSync } from "node:child_process"
import { mkdtempSync, rmSync, writeFileSync, copyFileSync } from "node:fs"
import { tmpdir } from "node:os"
import { join, resolve } from "node:path"
import { buildSync } from "esbuild"
import assert from "node:assert/strict"

const cwd = mkdtempSync(join(tmpdir(), "opencv-consumer-"))
const run = (cmd, args) => execFileSync(cmd, args, { encoding: "utf8", cwd })
try {
  const [pkg] = JSON.parse(
    execFileSync("npm", ["pack", "--silent", "--json", "--pack-destination", cwd], { encoding: "utf8" }),
  )
  const paths = pkg.files.map((f) => f.path)
  for (const name of [
    "dist/index.js",
    "dist/index.d.ts",
    "dist/node.js",
    "dist/node.d.ts",
    "dist/cli.js",
    "examples/detect.mjs",
    "LICENSE",
    "README.md",
    "FEATURES.md",
  ])
    assert.ok(paths.includes(name), name)
  assert.ok(paths.every((p) => !p.match(/^(src|scripts|reference|test|node_modules)\//)))
  writeFileSync(join(cwd, "package.json"), JSON.stringify({ private: true, type: "module" }))
  run("npm", [
    "install",
    "--prefer-offline",
    "--ignore-scripts",
    "--no-audit",
    "--no-fund",
    join(cwd, pkg.filename),
  ])
  copyFileSync("test/api.ts", join(cwd, "consumer.ts"))
  run(resolve("node_modules/.bin/tsc"), [
    "--noEmit",
    "--strict",
    "--module",
    "NodeNext",
    "--target",
    "ES2023",
    "consumer.ts",
  ])
  const demo = JSON.parse(
    run(process.execPath, ["node_modules/opencv-typescript/examples/detect.mjs", "report.png"]),
  )
  assert.equal(demo.inspected, 6)
  assert.deepEqual(demo.missingHoles, [{ x: 161, y: 161, width: 87, height: 87 }])
  const cli = join(cwd, "node_modules/.bin/opencv-ts")
  run(cli, ["edges", "report.png", "edges.png"])
  assert.deepEqual(JSON.parse(run(cli, ["info", "edges.png"])), {
    width: 408,
    height: 272,
    depth: 8,
    channels: 1,
  })
  buildSync({
    absWorkingDir: cwd,
    platform: "browser",
    bundle: true,
    entryPoints: ["opencv-typescript"],
    write: false,
  })
  console.log("Verified " + pkg.filename + " (" + pkg.size + " bytes), types, CLI, demo and browser entry")
} finally {
  rmSync(cwd, { recursive: true, force: true })
}
