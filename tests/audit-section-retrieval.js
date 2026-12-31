import fs from 'node:fs';
import path from 'node:path';
import { initializeRag, retrieveContext } from '../src/rag.js';

const inventoryPath = path.resolve('tests', 'grammar-sections.json');
const inventory = JSON.parse(fs.readFileSync(inventoryPath, 'utf8'));
const sections = inventory.parts.flatMap(part =>
  part.sections.map(section => ({ ...section, part: part.part }))
);

await initializeRag();

const results = [];
for (const section of sections) {
  const details = Array.isArray(section.subtopics) ? section.subtopics : [];
  const question = [section.title, ...details].join('. ');
  try {
    const matches = await retrieveContext(question, 5);
    results.push({
      section: section.section,
      part: section.part,
      title: section.title,
      query: question,
      matches: matches.map(match => ({
        chunkId: match.id,
        pageStart: match.pageStart,
        pageEnd: match.pageEnd,
        score: Number(match.score.toFixed(4)),
        semantic: Number(match.semantic.toFixed(4)),
        keyword: Number(match.keyword.toFixed(4)),
        topic: Number(match.topic.toFixed(4)),
        excerpt: match.content.slice(0, 350)
      }))
    });
    console.log(
      'Section ' + section.section + ': ' +
      matches.map(match => match.id + ' (' + match.score.toFixed(3) + ')').join(', ')
    );
  } catch (error) {
    results.push({
      section: section.section,
      part: section.part,
      title: section.title,
      query: question,
      error: error.message,
      matches: []
    });
    console.log('Section ' + section.section + ': ERROR - ' + error.message);
  }
}

const report = {
  generatedAt: new Date().toISOString(),
  book: inventory.book,
  note: 'Exploratory retrieval audit. Top matches are candidates only; this report does not establish relevance or answer faithfulness.',
  totalSections: sections.length,
  sectionsWithMatches: results.filter(result => result.matches.length > 0).length,
  results
};

const outputPath = path.resolve('tests', 'section-retrieval-audit.json');
fs.writeFileSync(outputPath, JSON.stringify(report, null, 2) + '\n', 'utf8');
console.log('\nAudited ' + results.length + ' sections.');
console.log('Report saved to: ' + outputPath);
