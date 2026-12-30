
import { readFile, writeFile, mkdir } from 'node:fs/promises';
import path from 'node:path';
import { createCanvas } from '@napi-rs/canvas';
import * as pdfjsLib from 'pdfjs-dist/legacy/build/pdf.mjs';
import { createWorker } from 'tesseract.js';

const inputFile = path.resolve(
  'documents',
  'Steps_to_Mastery_English_Grammar.pdf'
);

const outputFolder = path.resolve('extracted');

await mkdir(outputFolder, { recursive: true });

console.log('Loading PDF...');

const buffer = await readFile(inputFile);

const wasmFolder = new URL(
  '../node_modules/pdfjs-dist/wasm/',
  import.meta.url
).href;

const pdf = await pdfjsLib.getDocument({
  data: new Uint8Array(buffer),
  wasmUrl: wasmFolder
}).promise;

console.log(`Total pages: ${pdf.numPages}`);

console.log('Starting English OCR...');

const worker = await createWorker('eng');

let fullText = '';

try {
  for (let pageNumber = 1; pageNumber <= pdf.numPages; pageNumber++) {
    console.log(`Processing page ${pageNumber}/${pdf.numPages}`);

    const page = await pdf.getPage(pageNumber);

    const viewport = page.getViewport({ scale: 2 });

    const canvas = createCanvas(
      Math.ceil(viewport.width),
      Math.ceil(viewport.height)
    );

    const context = canvas.getContext('2d');

    await page.render({
      canvasContext: context,
      viewport
    }).promise;

    const image = canvas.toBuffer('image/png');

    const result = await worker.recognize(image);

    fullText += `\n\n--- PAGE ${pageNumber} ---\n\n`;
    fullText += result.data.text;
  }
} finally {
  await worker.terminate();
}

const outputFile = path.join(
  outputFolder,
  'Steps_to_Mastery_English_Grammar.txt'
);

await writeFile(outputFile, fullText, 'utf8');

console.log('\nOCR completed!');
console.log('Pages processed:', pdf.numPages);
console.log('Extracted characters:', fullText.length);
console.log('Saved to:', outputFile);
