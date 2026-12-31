import { readFile, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { pipeline } from '@huggingface/transformers';

const inputFile = path.resolve(
  'extracted',
  'Steps_to_Mastery_English_Grammar_chunks.json'
);

const outputFile = path.resolve(
  'extracted',
  'Steps_to_Mastery_English_Grammar_embeddings.json'
);

const MODEL = 'Xenova/all-MiniLM-L6-v2';

console.log('Loading chunks...');

const chunks = JSON.parse(
  await readFile(inputFile, 'utf8')
);

console.log('Total chunks:', chunks.length);

console.log('Loading embedding model...');

const extractor = await pipeline(
  'feature-extraction',
  MODEL
);

const embeddings = [];

for (let i = 0; i < chunks.length; i++) {
  console.log(`Embedding ${i + 1}/${chunks.length}`);

  const result = await extractor(
    chunks[i].content,
    {
      pooling: 'mean',
      normalize: true
    }
  );

  embeddings.push({
    id: chunks[i].id,
    pageStart: chunks[i].pageStart,
    pageEnd: chunks[i].pageEnd,
    start: chunks[i].start,
    end: chunks[i].end,
    content: chunks[i].content,
    embedding: Array.from(result.data)
  });
}

await writeFile(
  outputFile,
  JSON.stringify(embeddings),
  'utf8'
);

console.log('\nEmbedding completed!');
console.log('Total embeddings:', embeddings.length);
console.log('Vector dimensions:', embeddings[0].embedding.length);
console.log('Chunks with page metadata:', embeddings.filter(item =>
  Number.isInteger(item.pageStart) && Number.isInteger(item.pageEnd)
).length);
console.log('Saved to:', outputFile);
