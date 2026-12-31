import fs from 'node:fs';
import path from 'node:path';

const reportPath = path.resolve('tests', 'all-sections-question-report.json');
const chunksPath = path.resolve('extracted', 'Steps_to_Mastery_English_Grammar_chunks.json');
const embeddingsPath = path.resolve('extracted', 'Steps_to_Mastery_English_Grammar_embeddings.json');

function readJson(file) {
  if (!fs.existsSync(file)) throw new Error('File not found: ' + file);
  return JSON.parse(fs.readFileSync(file, 'utf8'));
}

const report = readJson(reportPath);
const chunks = readJson(chunksPath);
const embeddings = readJson(embeddingsPath);

if (!Array.isArray(chunks) || !Array.isArray(embeddings)) {
  throw new Error('Chunks or embeddings file is not a JSON array.');
}

const chunkById = new Map(chunks.map(item => [Number(item.id), item]));
const embeddingById = new Map(embeddings.map(item => [Number(item.id), item]));
const problemResults = report.results.filter(item =>
  item.status === 'FAIL' || item.status === 'REVIEW_REFUSAL'
);

console.log('LOCAL DATASET CHECK');
console.log('Chunks:', chunks.length);
console.log('Embeddings:', embeddings.length);
console.log('Report questions:', report.results.length);
console.log('Problem questions:', problemResults.length);
console.log('Embeddings missing chunk IDs:', embeddings.filter(item => !chunkById.has(Number(item.id))).length);
console.log('Chunks missing embedding IDs:', chunks.filter(item => !embeddingById.has(Number(item.id))).length);

const contentMismatches = [];
for (const [id, chunk] of chunkById) {
  const embedding = embeddingById.get(id);
  if (embedding && chunk.content !== embedding.content) contentMismatches.push(id);
}
console.log('Chunk/embedding text mismatches:', contentMismatches.length);
if (contentMismatches.length) console.log('Mismatched IDs:', contentMismatches.slice(0, 25).join(', '));

const sectionPatterns = {
  1: /countables? and uncountables?|countable and uncountable nouns?/i,
  3: /there is.{0,100}there are|some,? any and no/i,
  5: /possessive adjectives and pronouns/i,
  15: /can.?could|able to.{0,80}may|may.{0,80}might/i,
  28: /combining sentences/i,
  30: /parts of speech/i,
  36: /words often confused/i,
  37: /\\bidioms\\b/i
};

function excerpt(value, max = 520) {
  return String(value || '').replace(/\\s+/g, ' ').slice(0, max);
}

for (const item of problemResults) {
  console.log('\\n' + '='.repeat(72));
  console.log('SECTION ' + item.section + ' | ' + item.status);
  console.log('QUESTION: ' + item.question);
  console.log('ANSWER: ' + excerpt(item.answer, 850));

  console.log('\\nRETRIEVED SOURCE TEXT:');
  for (const source of item.sources || []) {
    const id = Number(source.chunkId);
    const record = embeddingById.get(id);
    console.log(
      '\\nChunk ' + id +
      ' | report pages ' + source.pageStart + '-' + source.pageEnd +
      ' | local pages ' + (record?.pageStart ?? '?') + '-' + (record?.pageEnd ?? '?')
    );
    console.log(record ? excerpt(record.content, 520) : 'CHUNK ID NOT FOUND IN LOCAL EMBEDDINGS');
  }

  const pattern = sectionPatterns[item.section];
  if (pattern) {
    const matches = chunks.filter(chunk => pattern.test(chunk.content)).slice(0, 3);
    console.log('\\nBOOK SECTION MATCHES:');
    if (!matches.length) {
      console.log('No matching section heading found in local chunks.');
    } else {
      for (const match of matches) {
        console.log(
          '\\nChunk ' + match.id +
          ' | pages ' + (match.pageStart ?? '?') + '-' + (match.pageEnd ?? '?')
        );
        console.log(excerpt(match.content, 700));
      }
    }
  }
}

console.log('\\nInspection complete. This script does not modify any files or regenerate embeddings.');
