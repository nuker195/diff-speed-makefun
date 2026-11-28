// diff-speed entry: node /bot/main.ts reads every case from /input/cases.json, answers each one alone with makefun-diff
// 1.0.0's patch (solve.js, a faster drop-in: the same answer for every input) and writes /output/answers.json, one
// answer per case in order. MAKEFUN_INPUT_DIR and MAKEFUN_OUTPUT_DIR stand in outside a container.
//
// The fast path (solve.js answerFile) works on the file's bytes as JSON.stringify wrote them; if they are anything
// else, it declines and the ordinary path parses the file, runs run() on each case and stringifies the answers.
import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { setFlagsFromString } from 'node:v8';

setFlagsFromString('--no-incremental-marking');

const { run, answerFile } = (await import(new URL('./solve.js', import.meta.url).href)) as {
  run: (input: unknown) => unknown;
  answerFile: (buf: Uint8Array) => Uint8Array | null;
};

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const raw = readFileSync(join(INPUT_DIR, 'cases.json'));
const fast = answerFile(raw);
if (fast !== null) writeFileSync(join(OUTPUT_DIR, 'answers.json'), fast);
else {
  const cases = JSON.parse(raw.toString('utf8')) as { id: string; input: unknown }[];
  const answers: unknown[] = [];
  for (const c of cases) answers.push(run(c.input));
  writeFileSync(join(OUTPUT_DIR, 'answers.json'), JSON.stringify(answers));
}
