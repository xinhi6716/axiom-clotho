"use strict";
const {readFileSync} = require("node:fs");
const assert = require("node:assert/strict");
const {fileURLToPath, pathToFileURL} = require("node:url");
const p=String.raw`C:\R&D #1 100%23 課堂\index.html`;
// The old slash-only file URL changes the selected path before any HTML runs.
assert.notEqual(fileURLToPath(new URL("file:///"+p.replaceAll("\\","/")), {windows:true}),p);
assert.equal(fileURLToPath(pathToFileURL(p,{windows:true}),{windows:true}),p);
// Static launcher policy, not a Windows cmd.exe runtime simulation.
const cmd=readFileSync(require("node:path").join(__dirname,"START_Clotho.cmd"),"ascii");
assert.doesNotMatch(cmd,/file:\/\/|--app=|msedge\.exe/i);
assert.match(cmd,/^setlocal EnableExtensions DisableDelayedExpansion\r?$/m);
assert.match(cmd,/^start "" "%~dp0index\.html"\r?$/m);
console.log("PASS: unsafe path-to-URL reproduced; documented shell association route checked statically.");
