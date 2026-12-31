import fs from 'node:fs';
import path from 'node:path';

const questionFile = path.resolve('tests', 'section-questions.json');
const questions = JSON.parse(fs.readFileSync(questionFile, 'utf8')).tests;
const apiUrl = process.env.RAG_API_URL || 'http://localhost:3000/api/ask';
const results = [];

console.log('Running ' + questions.length + ' section questions against ' + apiUrl + '\n');

for (const item of questions) {
  const checks = [];
  let payload = null;

  try {
    const response = await fetch(apiUrl, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question: item.question })
    });

    checks.push({ name: 'HTTP 200', pass: response.status === 200, detail: String(response.status) });
    payload = await response.json();

    const answer = typeof payload.answer === 'string' ? payload.answer.trim() : '';
    const sources = Array.isArray(payload.sources) ? payload.sources : [];
    const sourceIds = new Set(sources.map(source => Number(source.chunkId)));
    const citations = [...answer.matchAll(/\[Chunk\s+(\d+)\b[^\]]*\]/g)].map(match => Number(match[1]));
    const invalidCitations = citations.filter(id => !sourceIds.has(id));
    const refusal = answer.toLowerCase().includes("couldn't find enough information");

    checks.push({ name: 'Non-empty answer', pass: answer.length > 0, detail: answer ? answer.slice(0, 180) : 'empty' });
    checks.push({ name: 'At least one source', pass: sources.length > 0, detail: sources.length + ' source(s)' });
    checks.push({ name: 'At least one chunk citation', pass: citations.length > 0, detail: citations.length + ' citation(s)' });
    checks.push({
      name: 'Citations match returned sources',
      pass: invalidCitations.length === 0,
      detail: invalidCitations.length ? 'invalid: ' + [...new Set(invalidCitations)].join(', ') : 'valid'
    });

    results.push({
      section: item.section,
      question: item.question,
      status: checks.every(check => check.pass) ? (refusal ? 'REVIEW_REFUSAL' : 'STRUCTURE_OK_REVIEW_CONTENT') : 'FAIL',
      refusal,
      checks,
      answer,
      sources
    });
  } catch (error) {
    checks.push({ name: 'Request completed', pass: false, detail: error.message });
    results.push({
      section: item.section,
      question: item.question,
      status: 'FAIL',
      refusal: false,
      checks,
      answer: '',
      sources: []
    });
  }

  const result = results.at(-1);
  const symbol = result.status === 'FAIL' ? 'FAIL' : result.status === 'REVIEW_REFUSAL' ? 'REVIEW' : 'OK*';
  console.log('[' + symbol + '] Section ' + item.section + ': ' + item.question);
  for (const check of result.checks) {
    console.log('  ' + (check.pass ? '✓' : '✗') + ' ' + check.name + ': ' + check.detail);
  }
}

const counts = {
  total: results.length,
  structureOk: results.filter(item => item.status === 'STRUCTURE_OK_REVIEW_CONTENT').length,
  refusalReview: results.filter(item => item.status === 'REVIEW_REFUSAL').length,
  failed: results.filter(item => item.status === 'FAIL').length
};
const report = {
  generatedAt: new Date().toISOString(),
  apiUrl,
  note: 'Automated structural checks only. STRUCTURE_OK_REVIEW_CONTENT does not prove factual correctness or section relevance. Review answers and source excerpts before declaring a section verified.',
  summary: counts,
  results
};

const outputPath = path.resolve('tests', 'all-sections-question-report.json');
fs.writeFileSync(outputPath, JSON.stringify(report, null, 2) + '\n', 'utf8');

console.log('\nSummary: ' + counts.structureOk + ' structurally okay; ' +
  counts.refusalReview + ' refusal(s) to review; ' + counts.failed + ' failed.');
console.log('Report saved to: ' + outputPath);
