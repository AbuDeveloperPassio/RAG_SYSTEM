
import { readFile, writeFile } from 'node:fs/promises';
import path from 'node:path';

const inputFile = path.resolve(
  'extracted',
  'Steps_to_Mastery_English_Grammar_cleaned.txt'
);

const outputFile = path.resolve(
  'extracted',
  'Steps_to_Mastery_English_Grammar_chunks.json'
);

const CHUNK_SIZE = 600;
const CHUNK_OVERLAP = 120;

console.log('Reading cleaned text...');

const text = await readFile(inputFile, 'utf8');

const chunks = [];

let start = 0;

while (start < text.length) {
  let end = Math.min(start + CHUNK_SIZE, text.length);

  if (end < text.length) {
    const searchStart = start + Math.floor(CHUNK_SIZE * 0.7);

    const boundaries = [
      text.lastIndexOf('\n\n', end),
      text.lastIndexOf('\n', end),
      text.lastIndexOf('. ', end),
      text.lastIndexOf('? ', end)
    ];

    const validBoundaries = boundaries.filter(
      position => position >= searchStart
    );

    if (validBoundaries.length > 0) {
      end = Math.max(...validBoundaries) + 1;
    }
  }

  const content = text.slice(start, end).trim();

  if (content.length > 0) {
    chunks.push({
      id: chunks.length + 1,
      start,
      end,
      content
    });
  }

  if (end >= text.length) break;

  start = Math.max(start + 1, end - CHUNK_OVERLAP);
}

await writeFile(
  outputFile,
  JSON.stringify(chunks, null, 2),
  'utf8'
);

console.log('\nChunking completed!');
console.log('Total chunks:', chunks.length);
console.log('Maximum chunk size:', CHUNK_SIZE);
console.log('Overlap:', CHUNK_OVERLAP);
console.log('Saved to:', outputFile);
