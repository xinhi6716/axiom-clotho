"use strict";
// Regression for the classroom RRAM demo's recipe-level outcome estimand.
const assert = require("node:assert/strict");
const { parse, run, exportCSV } = require("./model.js");
require("./examples.js");

const trainingOnly = global.ClothoExamples["01_rail_active"]
    .trim().split(/\r?\n/).filter(line => !line.startsWith("test,"));

// At voltage=0 both models predict 0 regardless of their fitted coefficients.
// This makes each observed |current| a hand-checkable prediction error.
const testRows = [
    "test,101,A1,0,0,0,0,1",
    "test,101,A1,1,0,0,0,",
    "test,101,A1,2,0,0,0,-3",
    "test,101,A2,0,0,0,0,-8",
    "test,101,A2,1,0,0,0,",
    "test,102,B1,0,0,0,0,20",
    "test,103,C1,0,0,0,0,",
    "test,103,C1,1,0,0,0,",
];
const evaluate = rows => run(parse([...trainingOnly, ...rows].join("\n")));
const result = evaluate(testRows);
// Recipe 101: ((1+3)/2 + 8)/2 = 5; recipe 102: 20.
// Recipe 103 has no truth and cannot contribute zero or count in the mean.
// Pooled point MAE would be 8; pooled labeled-device MAE would be 10.
assert.deepEqual(result.mae, [12.5, 12.5]);
assert.equal(result.observed, 4);
assert.equal(result.testCount, 8);
assert.equal(result.scoredDevices, 3);
assert.equal(result.devices.size, 4);
assert.equal(result.scoredRecipes, 2);
assert.equal(result.testRecipes, 3);

const predictions = output => Object.fromEntries([...output.devices].map(([id, device]) =>
    [id, device.rows.map(row => [row.step, row.bounded, row.additive])]));
const noTruth = evaluate(testRows.map(line => line.replace(/,[^,]*$/, ",")));
assert.deepEqual(noTruth.mae, [null, null]);
assert.equal(noTruth.observed, 0);
assert.equal(noTruth.scoredDevices, 0);
assert.equal(noTruth.scoredRecipes, 0);
assert.deepEqual(noTruth.models, result.models);
assert.deepEqual(predictions(noTruth), predictions(result));

const reordered = evaluate(testRows.slice().reverse());
assert.deepEqual(reordered.mae, result.mae);
assert.deepEqual(predictions(reordered), predictions(result));

const [header, ...out] = exportCSV(result).trim().split(/\r?\n/);
assert.match(header, /current,bounded_prediction,additive_prediction$/);
assert.equal(out.length, testRows.length);
const unlabeled = out.find(line => line.startsWith("103,C1,0,")).split(",");
assert.deepEqual(unlabeled.slice(-3), ["", "0", "0"]);
console.log("PASS: hierarchical MAE, mixed missing truth, step order and all-point export.");
