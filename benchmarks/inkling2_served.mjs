// Reuse llmprobe's stream timing and token accounting on a short, fixed workload.
// This is not the full llmprobe benchmark or a score comparable to its ladder.
import { readFile, writeFile, mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { createHash } from 'node:crypto';
import { parseArgs } from 'node:util';

const { values } = parseArgs({ options: {
  bundle: { type: 'string' }, url: { type: 'string' }, model: { type: 'string' },
  output: { type: 'string' }, tokens: { type: 'string', default: '32' },
  runs: { type: 'string', default: '3' }, tag: { type: 'string', default: 'inkling-native' },
} });
for (const key of ['bundle', 'url', 'model', 'output']) {
  if (!values[key]) throw new Error(`--${key} required`);
}
const tokens = Number(values.tokens), runs = Number(values.runs);
if (!Number.isInteger(tokens) || tokens < 8 || !Number.isInteger(runs) || runs < 1) {
  throw new Error('tokens must be an integer >= 8; runs must be positive');
}
const original = await readFile(values.bundle, 'utf8');
const entry = 'main().catch((error) => {\n  console.error("Fatal error:", error);\n  process.exit(2);\n});';
if (original.split(entry).length !== 2) throw new Error('Unsupported llmprobe CLI entrypoint');
const directory = await mkdtemp(join(tmpdir(), 'metal-xray-llmprobe-'));
try {
  const modulePath = join(directory, 'timing.mjs');
  await writeFile(modulePath, original.replace(entry, 'export { EngineClient, chatAdapter, timedRun };'));
  const { EngineClient, chatAdapter, timedRun } = await import(pathToFileURL(modulePath));
  const config = {
    baseUrl: values.url, model: values.model, timeoutMs: 15000,
    reasoningEffort: 'none', thinkingOff: 'vendor',
  };
  const ctx = { config, client: new EngineClient(config), adapters: new Map([['chat', chatAdapter]]) };
  const samples = [];
  for (let index = -1; index < runs; index++) {
    const prompt = `Task ${values.tag}-${index}: Write a Python function that adds two integers. Include a docstring and an example.`;
    const sample = await timedRun(ctx, 'chat', prompt, tokens, { ignore_eos: true, min_tokens: tokens });
    if (sample.error || sample.outputTokens !== tokens) {
      throw new Error(`Fixed-work request failed: ${JSON.stringify(sample)}`);
    }
    samples.push({ warmup: index === -1, prompt, ...sample });
  }
  const measured = samples.filter(sample => !sample.warmup);
  const median = key => {
    const numbers = measured.map(sample => sample[key]).filter(value => typeof value === 'number').sort((a, b) => a - b);
    if (!numbers.length) return null;
    const middle = Math.floor(numbers.length / 2);
    return numbers.length % 2 ? numbers[middle] : (numbers[middle - 1] + numbers[middle]) / 2;
  };
  const report = {
    scope: 'Short fixed-work llmprobe timedRun; not the standard llmprobe benchmark',
    bundle: resolve(values.bundle), bundleSha256: createHash('sha256').update(original).digest('hex'),
    model: values.model, tokens, runs, samples,
    medianDecodeTokPerSec: median('decodeTokPerSec'), medianTtftMs: median('ttftMs'),
    medianWallMs: median('wallMs'),
  };
  await writeFile(values.output, `${JSON.stringify(report, null, 2)}\n`);
  console.log(JSON.stringify({ decode: report.medianDecodeTokPerSec, ttft: report.medianTtftMs, wall: report.medianWallMs }));
} finally {
  await rm(directory, { recursive: true, force: true });
}
