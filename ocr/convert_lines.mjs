// stdin: Cyrillic lines -> stdout: traditional script lines (gege-converter, MIT)
// GEGE_CONVERTER=/path/to/gege-converter/dist/index.js, or `npm i gege-converter` next to this file
const { convert } = await import(process.env.GEGE_CONVERTER || 'gege-converter');
import readline from 'node:readline';
const rl = readline.createInterface({ input: process.stdin });
for await (const line of rl) { if (line.trim()) process.stdout.write(convert(line) + '\n'); }
