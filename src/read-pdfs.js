
import { readdir, readFile, mkdir, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { getDocumentProxy, extractText } from 'unpdf';

const documentsFolder = path.resolve('documents');
const outputFolder = path.resolve('extracted');

await mkdir(outputFolder, { recursive: true });

const files = await readdir(documentsFolder);
const pdfFiles = files.filter(file => file.toLowerCase().endsWith('.pdf'));

if (pdfFiles.length === 0) {
  console.log('No PDF files found in documents folder.');
  process.exit(0);
}

for (const file of pdfFiles) {
  console.log(`\nReading: ${file}`);

  const buffer = await readFile(path.join(documentsFolder, file));

  const pdf = await getDocumentProxy(new Uint8Array(buffer));

  const { totalPages, text } = await extractText(pdf, {
    mergePages: true
  });

  const outputName = file.replace(/\.pdf$/i, '.txt');

  await writeFile(
    path.join(outputFolder, outputName),
    text,
    'utf8'
  );

  console.log('Pages:', totalPages);
  console.log('Characters:', text.length);
  console.log('Saved:', outputName);
}

console.log('\nPDF extraction completed!');
