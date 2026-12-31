import { readFile, writeFile } from 'node:fs/promises';
import path from 'node:path';

const inputFile = path.resolve(
  'extracted',
  'Steps_to_Mastery_English_Grammar.txt'
);

const outputFile = path.resolve(
  'extracted',
  'Steps_to_Mastery_English_Grammar_cleaned.txt'
);

console.log('Reading extracted text...');

let text = await readFile(inputFile, 'utf8');

// Preserve page markers and keep each marker on its own line.
text = text.replace(
  /^[ \t]*(--- PAGE \d+ ---)[ \t]*$/gm,
  '\n$1\n'
);

// Remove excessive blank lines.
text = text.replace(/\n{3,}/g, '\n\n');

// Remove spaces at the beginning and end of lines.
text = text
  .split('\n')
  .map(line => line.trim())
  .join('\n');

// Remove excessive spaces.
text = text.replace(/[ \t]{2,}/g, ' ');

text = text.trim();

await writeFile(outputFile, text, 'utf8');

const pageNumbers = [...text.matchAll(/^--- PAGE (\d+) ---$/gm)]
  .map(([, page]) => Number(page));

console.log('Cleaning completed!');
console.log('Characters:', text.length);
console.log('Page markers preserved:', pageNumbers.length);
console.log('First page marker:', pageNumbers[0] ?? 'None');
console.log('Last page marker:', pageNumbers.at(-1) ?? 'None');
console.log('Saved to:', outputFile);
