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

// Larger target chunks help keep headings and their explanations together.
const CHUNK_SIZE = 900;
const CHUNK_OVERLAP = 150;

console.log('Reading cleaned text...');

const text = await readFile(inputFile, 'utf8');

// Keep original text offsets while using line boundaries as safer split points.
const lines = [];
let offset = 0;

for (const rawLine of text.split('\n')) {
  const line = rawLine.trim();
  const start = offset;
  offset += rawLine.length + 1;

  if (line) {
    lines.push({ text: line, start, end: start + rawLine.length });
  }
}

const headingPattern =
  /^(?:(?:\([a-z0-9]+\)|\([ivx]+\))\s*)?(?:formation\s+of\s+|[A-Z][A-Z\s&-]{2,}$)/i;

const chunks = [];
let currentLines = [];
let currentLength = 0;

function saveChunk(group) {
  if (!group.length) return;

  const start = group[0].start;
  const end = group[group.length - 1].end;
  const content = text.slice(start, end).trim();

  if (content) {
    chunks.push({
      id: chunks.length + 1,
      start,
      end,
      content
    });
  }
}

for (const line of lines) {
  const isHeading = headingPattern.test(line.text);

  // Start a new chunk at a detected section heading. This prevents a
  // heading from being stranded at the end of the previous chunk.
  if (isHeading && currentLines.length) {
    saveChunk(currentLines);
    currentLines = [];
    currentLength = 0;
  }

  // If a line would exceed the target, save the current group and carry
  // a small whole-line overlap into the next chunk.
  if (
    currentLines.length &&
    currentLength + line.text.length + 1 > CHUNK_SIZE
  ) {
    const previous = currentLines;
    saveChunk(previous);

    const overlap = [];
    let overlapLength = 0;

    for (let i = previous.length - 1; i >= 0; i--) {
      const candidate = previous[i];
      const size = candidate.text.length + 1;
      if (overlapLength + size > CHUNK_OVERLAP) break;
      overlap.unshift(candidate);
      overlapLength += size;
    }

    currentLines = overlap;
    currentLength = overlapLength;
  }

  currentLines.push(line);
  currentLength += line.text.length + 1;
}

saveChunk(currentLines);

await writeFile(
  outputFile,
  JSON.stringify(chunks, null, 2),
  'utf8'
);

console.log('\nParagraph-aware chunking completed!');
console.log('Total chunks:', chunks.length);
console.log('Target chunk size:', CHUNK_SIZE);
console.log('Overlap:', CHUNK_OVERLAP);
console.log('Saved to:', outputFile);
console.log('Next step: regenerate embeddings after checking the chunk output.');
