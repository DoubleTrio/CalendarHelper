import { build, context } from "esbuild";
import { copyFile, mkdir } from "node:fs/promises";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";

// Background scripts use Axios's browser build, served locally under extension CSP.
const require = createRequire(import.meta.url);
const axiosDist = join(dirname(require.resolve("axios/package.json")), "dist");
await mkdir("extension/build", { recursive: true });
await copyFile(join(axiosDist, "axios.min.js"), "extension/build/axios.min.js");
await copyFile(join(axiosDist, "axios.min.js.map"), "extension/build/axios.min.js.map");

// Bundle React locally: extension pages cannot depend on a CDN or eval-based dev server.
const watch = process.argv.includes("--watch");
const options = {
    entryPoints: ["extension/popup/main.jsx"],
    outfile: "extension/build/popup.js",
    bundle: true,
    format: "iife",
    platform: "browser",
    target: "firefox128",
    jsx: "automatic",
    sourcemap: "linked",
    minify: !watch,
    define: { "process.env.NODE_ENV": JSON.stringify(watch ? "development" : "production") }
};
if (watch) {
    const builder = await context(options);
    await builder.watch();
    console.log("Watching popup source. Reopen the Firefox popup after each rebuild.");
} else {
    await build(options);
    console.log("Built extension/build/popup.js");
}
