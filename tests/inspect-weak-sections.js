import fs from 'node:fs';
import path from 'node:path';

const audit = JSON.parse(fs.readFileSync(path.resolve('tests', 'section-retrieval-audit.json'), 'utf8'));
const embeddings = JSON.parse(fs.readFileSync(
  path.resolve('extracted', 'Steps_to_Mastery_English_Grammar_embeddings.json'),
  'utf8'
));
const byId = new Map(embeddings.map(chunk => [Number(chunk.id), chunk]));
const inspectSections = [12, 18, 19, 21, 29];

for (const sectionId of inspectSections) {
  const result = audit.results.find(item => item.section === sectionId);
  if (!result) continue;

  console.log('\n' + '='.repeat(90));
  console.log('SECTION ' + result.section + ': ' + result.title);
  console.log('Query: ' + result.query);

  for (const match of result.matches) {
    const chunk = byId.get(Number(match.chunkId));
    console.log('\n' + '-'.repeat(70));
    console.log(
      'CHUNK ' + match.chunkId +
      ' | PDF page marker ' + (chunk?.pageStart ?? match.pageStart) +
      '-' + (chunk?.pageEnd ?? match.pageEnd) +
      ' | score ' + match.score
    );
    console.log(chunk?.content ?? '[Chunk not found in embeddings file]');
  }
}
