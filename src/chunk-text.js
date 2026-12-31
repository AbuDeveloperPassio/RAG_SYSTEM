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

const CHUNK_SIZE = 900;
const CHUNK_OVERLAP = 150;

console.log('Reading cleaned text...');

const text = await readFile(inputFile, 'utf8');

const lines = [];
let offset = 0;
let currentPage = null;

for (const rawLine of text.split('\n')) {
  const line = rawLine.trim();
  const start = offset;
  offset += rawLine.length + 1;

  const pageMarker = line.match(/^--- PAGE (\d+) ---$/);
  if (pageMarker) {
    currentPage = Number(pageMarker[1]);
    continue;
  }

  if (line) {
    lines.push({
      text: line,
      start,
      end: start + rawLine.length,
      page: currentPage
    });
  }
}

// Keep the uppercase-heading test case-sensitive. The previous /i flag
// accidentally treated ordinary lowercase OCR lines as section headings.
function isSectionHeading(value) {
  const formationHeading =
    /^(?:\([a-z0-9]+\)\s*)?formation\s+of\s+/i.test(value);

  const uppercaseHeading =
    /^(?:\([A-Z0-9]+\)\s*)?[A-Z][A-Z\s&-]{2,}$/.test(value);

  return formationHeading || uppercaseHeading;
}

const chunks = [];
let currentLines = [];
let currentLength = 0;

function saveChunk(group) {
  if (!group.length) return;

  const start = group[0].start;
  const end = group[group.length - 1].end;
  const content = group.map(line => line.text).join('\n').trim();

  if (content) {
    chunks.push({
      id: chunks.length + 1,
      pageStart: group[0].page,
      pageEnd: group[group.length - 1].page,
      start,
      end,
      content
    });
  }
}

for (const line of lines) {
  if (isSectionHeading(line.text) && currentLines.length) {
    saveChunk(currentLines);
    currentLines = [];
    currentLength = 0;
  }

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

const pagesCovered = new Set();
for (const chunk of chunks) {
  if (Number.isInteger(chunk.pageStart) && Number.isInteger(chunk.pageEnd)) {
    for (let page = chunk.pageStart; page <= chunk.pageEnd; page++) {
      pagesCovered.add(page);
    }
  }
}

console.log('\nParagraph-aware chunking completed!');
console.log('Total chunks:', chunks.length);
console.log('Target chunk size:', CHUNK_SIZE);
console.log('Overlap:', CHUNK_OVERLAP);
console.log('Chunks with page metadata:', chunks.filter(c =>
  Number.isInteger(c.pageStart) && Number.isInteger(c.pageEnd)
).length);
console.log('Pages represented in chunks:', pagesCovered.size);
console.log('Saved to:', outputFile);
console.log('Next step: inspect chunks, then regenerate embeddings.');
