import { copyFile, mkdir, readFile, readdir } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const projectRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const outputRoot = path.join(projectRoot, '.vercel', 'output');
const functionRoots = (await readdir(path.join(outputRoot, 'functions'), { withFileTypes: true }))
  .filter(entry => entry.isDirectory() && entry.name.endsWith('.func'))
  .map(entry => path.join(outputRoot, 'functions', entry.name));

let functionRoot;
for (const candidate of functionRoots) {
  try {
    const config = JSON.parse(await readFile(path.join(candidate, '.vc-config.json'), 'utf8'));
    if (config.handler === 'src/index.js') {
      functionRoot = candidate;
      break;
    }
  } catch {
    // Ignore non-Node or incomplete function folders and check the next one.
  }
}

if (!functionRoot) throw new Error('Could not find the built Express function for src/index.js.');

const dataFiles = [
  'extracted/Steps_to_Mastery_English_Grammar_embeddings.json',
  'extracted/Steps_to_Mastery_English_Grammar_chunks.json',
  'extracted/Steps_to_Mastery_English_Grammar.txt',
  'extracted/Steps_to_Mastery_English_Grammar_cleaned.txt',
  'tests/grammar-sections.json'
];

for (const relativePath of dataFiles) {
  const source = path.join(projectRoot, relativePath);
  const target = path.join(functionRoot, relativePath);
  await mkdir(path.dirname(target), { recursive: true });
  await copyFile(source, target);
  const sourceBytes = await readFile(source);
  const targetBytes = await readFile(target);
  if (!sourceBytes.equals(targetBytes)) {
    throw new Error(\`Staged function data differs from its source: \${relativePath}\`);
  }
  if (relativePath.endsWith('.json')) JSON.parse(targetBytes.toString('utf8'));
  console.log(\`Staged \${relativePath} (\${targetBytes.byteLength} bytes).\`);
}

// Transformers.js imports sharp while loading, even for text-only embeddings.
// Windows builds can omit sharp's WASM payload from the traced function, but a
// Linux Vercel runtime needs this fallback when its native sharp package is not
// present in a prebuilt artifact.
const sharpWasmSourceDir = path.join(projectRoot, 'node_modules', '@img', 'sharp-wasm32', 'lib');
const sharpWasmTargetDir = path.join(functionRoot, 'node_modules', '@img', 'sharp-wasm32', 'lib');
const sharpWasmFiles = (await readdir(sharpWasmSourceDir)).filter(name => name.endsWith('.wasm'));
if (sharpWasmFiles.length === 0) throw new Error('The sharp WASM fallback payload is missing from node_modules.');
await mkdir(sharpWasmTargetDir, { recursive: true });
for (const filename of sharpWasmFiles) {
  const source = path.join(sharpWasmSourceDir, filename);
  const target = path.join(sharpWasmTargetDir, filename);
  await copyFile(source, target);
  const sourceBytes = await readFile(source);
  const targetBytes = await readFile(target);
  if (!sourceBytes.equals(targetBytes)) throw new Error(`Staged sharp WASM payload differs from source: ${filename}`);
  console.log(`Staged sharp Linux fallback payload ${filename} (${targetBytes.byteLength} bytes).`);
}

const embeddings = JSON.parse(await readFile(path.join(functionRoot, dataFiles[0]), 'utf8'));
const chunkOffsets = JSON.parse(await readFile(path.join(functionRoot, dataFiles[1]), 'utf8'));
const inventory = JSON.parse(await readFile(path.join(functionRoot, dataFiles[4]), 'utf8'));
const sectionCount = inventory.parts.flatMap(part => part.sections || []).length;
if (![542, 864].includes(embeddings.length) || chunkOffsets.length !== embeddings.length || sectionCount !== 42) {
  throw new Error(\`Unexpected function data counts: \${embeddings.length} embeddings, \${chunkOffsets.length} offset rows, \${sectionCount} sections.\`);
}
if (chunkOffsets.some((chunk, index) =>
  chunk.id !== embeddings[index]?.id || chunk.content !== embeddings[index]?.content
)) {
  throw new Error('Function chunk offsets do not align with the embedding IDs and text.');
}

console.log(\`Verified function-local data: \${embeddings.length} embeddings, matching offsets, and \${sectionCount} section descriptors.\`);
