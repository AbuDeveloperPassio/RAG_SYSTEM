import { readFile } from 'node:fs/promises';
import path from 'node:path';
import { pipeline } from '@huggingface/transformers';

const MODEL = 'Xenova/all-MiniLM-L6-v2';
const embeddingsPath = path.resolve('extracted', 'Steps_to_Mastery_English_Grammar_embeddings.json');

let chunks = [];
let embedder;

function cosineSimilarity(a, b) {
  let dot = 0;
  for (let i = 0; i < a.length; i++) dot += a[i] * b[i];
  return dot;
}

function tokenize(text) {
  return text.toLowerCase()
    .replace(/[^a-z0-9\s]/g, ' ')
    .split(/\s+/)
    .filter(Boolean)
    .map(word => {
      if (word.length > 4 && word.endsWith('ies')) return word.slice(0, -3) + 'y';
      if (word.length > 3 && word.endsWith('s')) return word.slice(0, -1);
      return word;
    });
}

const stopWords = new Set([
  'what', 'are', 'the', 'how', 'does', 'is', 'a', 'an', 'from',
  'or', 'in', 'of', 'to', 'and', 'explain', 'this', 'that', 'be',
  'they', 'it', 'can', 'some', 'many', 'much', 'various'
]);

function queryWords(question) {
  return [...new Set(tokenize(question).filter(
    word => word.length > 2 && !stopWords.has(word)
  ))];
}

function keywordScore(question, content) {
  const words = queryWords(question);
  const contentWords = new Set(tokenize(content));
  if (!words.length) return 0;
  return words.filter(word => contentWords.has(word)).length / words.length;
}

const topics = [
  ['noun', /\bnouns?\b/i],
  ['adjective', /\badjectives?\b/i],
  ['verb', /\bverbs?\b/i],
  ['adverb', /\badverbs?\b/i],
  ['pronoun', /\bpronouns?\b/i],
  ['article', /\barticles?\b/i],
  ['preposition', /\bprepositions?\b/i],
  ['conjunction', /\bconjunctions?\b/i]
];

function topicScore(question, content) {
  const topic = topics.find(([, pattern]) => pattern.test(question));
  if (!topic) return 0;
  const [name] = topic;
  const text = content.toLowerCase().replace(/\s+/g, ' ');

  if (/\bformation\b|\bformed\b|\bforming\b|\bform\b/i.test(question)) {
    const heading = new RegExp('formation\\s+of\\s+' + name + 's?', 'i');
    const explanation = new RegExp('\\b' + name + 's?\\s+(?:are|may be)\\s+formed\\b', 'i');
    if (explanation.test(text)) return 1;
    if (heading.test(text)) return 0.7;
    return 0;
  }

  if (name === 'pronoun' &&
      /pronoun\s+is\s+used\s+instead\s+of\s+a\s+noun/i.test(text)) return 1;

  const definition = new RegExp(
    '\\b' + name + 's?\\b.{0,70}\\b(?:is|are|means|called|used to describe|describes)\\b',
    'i'
  );
  if (definition.test(text)) return 0.65;

  if (name === 'adjective' &&
      /adjective.{0,100}(?:describ|qualif|modify).{0,80}noun|(?:describ|qualif|modify).{0,80}noun.{0,80}adjective/i.test(text)) {
    return 0.8;
  }
  return 0.05;
}

function isAdjectiveDefinitionQuestion(question) {
  // Match direct adjective-definition requests only, not comparisons such as
  // "possessive adjectives vs possessive pronouns".
  return /\bwhat is an adjective\b|\bdefine an adjective\b|\bdefinition of an adjective\b|\bmeaning of an adjective\b|\bwhat are adjectives\b/i.test(question);
}

function retrieveAdjectiveDefinition() {
  // Chunk 391 contains the book's introductory definition and examples.
  const index = chunks.findIndex(chunk =>
    /old man was walking/i.test(chunk.content) &&
    /adjective/i.test(chunk.content)
  );
  if (index === -1) return [];

  const chunk = chunks[index];
  return [{
    id: chunk.id,
    content: chunk.content,
    pageStart: chunk.pageStart,
    pageEnd: chunk.pageEnd,
    score: 1,
    semantic: 0,
    keyword: 1,
    topic: 1
  }];
}

function isPronounTypesQuestion(question) {
  return /\b(?:types|kinds|different)\s+of\s+pronouns?\b|\bpronoun\s+types\b|\bclassification\s+of\s+pronouns?\b/i.test(question);
}

function retrievePronounSections() {
  // These patterns identify actual explanatory sections, not table-of-contents entries.
  const sectionPatterns = [
    /SECTION\s*4[\s\S]{0,180}PERSONAL PRONOUNS/i,
    /SECTION\s*5[\s\S]{0,180}POSSESSIVE ADJECTIVES AND PRONOUNS/i,
    /SECTION\s*13[\s\S]{0,500}\b(?:myself|yourself|himself|herself|itself)\b/i,
    /INTERROGATIVE PRONOUNS/i,
    /SECTION\s*27[\s\S]{0,180}RELATIVE CLAUSES/i
  ];

  const selected = new Map();
  for (const pattern of sectionPatterns) {
    const index = chunks.findIndex(chunk => pattern.test(chunk.content));
    if (index === -1) continue;

    // Include the section chunk and its next chunk where the explanation continues.
    for (const offset of [0, 1]) {
      const chunk = chunks[index + offset];
      if (!chunk) continue;
      if (!selected.has(chunk.id)) {
        selected.set(chunk.id, {
          id: chunk.id,
          content: chunk.content,
          pageStart: chunk.pageStart,
          pageEnd: chunk.pageEnd,
          score: offset === 0 ? 1 : 0.95,
          semantic: 0,
          keyword: 1,
          topic: 1
        });
      }
    }
  }
  return [...selected.values()];
}

function retrieveSectionChunks(startPattern, nextSectionPattern = null, limit = 5) {
  const startIndex = chunks.findIndex(chunk => startPattern.test(chunk.content));
  if (startIndex === -1) return [];

  const selected = [];
  for (let i = startIndex; i < chunks.length && selected.length < limit; i++) {
    const chunk = chunks[i];
    if (i > startIndex && nextSectionPattern && nextSectionPattern.test(chunk.content)) {
      break;
    }

    selected.push({
      id: chunk.id,
      content: chunk.content,
      pageStart: chunk.pageStart,
      pageEnd: chunk.pageEnd,
      score: 1 - selected.length * 0.01,
      semantic: 0,
      keyword: 1,
      topic: 1
    });
  }
  return selected;
}

export async function initializeRag() {
  console.log('Loading grammar embeddings...');
  chunks = JSON.parse(await readFile(embeddingsPath, 'utf8'));
  if (!Array.isArray(chunks) || !chunks.length) {
    throw new Error('The grammar embeddings file is empty or invalid.');
  }

  console.log('Loading embedding model...');
  embedder = await pipeline('feature-extraction', MODEL);
  console.log('RAG retrieval ready. Chunks:', chunks.length);
}

export async function retrieveContext(question, limit = 5) {
  if (!embedder || !chunks.length) {
    throw new Error('RAG has not been initialized.');
  }

  if (isPronounTypesQuestion(question)) {
    const sectionResults = retrievePronounSections();
    if (sectionResults.length) return sectionResults;
  }

  // Route clearly named grammar topics to their actual book sections.
  if (/\bpossessive adjectives?\b/i.test(question) &&
      /\bpossessive pronouns?\b/i.test(question)) {
    const sectionResults = retrieveSectionChunks(
      /SECTION\s*5[\s\S]{0,180}POSSESSIVE ADJECTIVES AND PRONOUNS/i,
      /SECTION\s*6\b/i,
      3
    );
    if (sectionResults.length) return sectionResults;
  }

  if (/\bcombining sentences\b/i.test(question)) {
    const sectionResults = retrieveSectionChunks(
      /SECTION\s*28[\s\S]{0,180}COMBINING SENTENCES/i,
      /SECTION\s*29\b/i,
      5
    );
    if (sectionResults.length) return sectionResults;
  }

  if (/\bidioms?\b/i.test(question)) {
    const sectionResults = retrieveSectionChunks(
      /SECTION\s*37[\s\S]{0,180}IDIOMS/i,
      /SECTION\s*38\b/i,
      5
    );
    if (sectionResults.length) return sectionResults;
  }

  if (/\bplural(?:s)?\b/i.test(question) && /\b(?:form|forming|rule|rules|example|examples|noun|nouns)\b/i.test(question)) {
    // Section 39 contains the book's actual plural-formation rules (Chunks 498-506).
    // Keep the final chunk because it includes the last plural-rule subsection
    // before the next section heading.
    const sectionResults = retrieveSectionChunks(
      /SECTION\s*39[\s\S]{0,120}\bPLURALS\b/i,
      null,
      9
    );
    if (sectionResults.length) return sectionResults;
  }

  if (/\bcountable\b/i.test(question) && /\buncountable\b/i.test(question)) {
    const sectionResults = retrieveSectionChunks(
      /\(A\)\s*COUNTABLES AND UNCOUNTABLES/i,
      /SECTION\s*2\b/i,
      2
    );
    if (sectionResults.length) return sectionResults;
  }

  if (/\bparts of speech\b/i.test(question) && !/\bformation\b/i.test(question)) {
    const sectionResults = retrieveSectionChunks(
      /INTRODUCTION\s+Parts of Speech/i,
      /SECTION\s*31\b/i,
      5
    );
    if (sectionResults.length) return sectionResults;
  }

  if (isAdjectiveDefinitionQuestion(question)) {
    const definitionResults = retrieveAdjectiveDefinition();
    if (definitionResults.length) return definitionResults;
  }

  const output = await embedder([question], { pooling: 'mean', normalize: true });
  const [questionVector] = output.tolist();

  const results = chunks.map(chunk => {
    const semantic = cosineSimilarity(questionVector, chunk.embedding);
    const keyword = keywordScore(question, chunk.content);
    const topic = topicScore(question, chunk.content);
    const score = semantic * 0.45 + keyword * 0.25 + topic * 0.30;
    return {
      id: chunk.id,
      content: chunk.content,
      pageStart: chunk.pageStart,
      pageEnd: chunk.pageEnd,
      score,
      semantic,
      keyword,
      topic
    };
  });

  results.sort((a, b) => b.score - a.score);
  return results.slice(0, limit);
}
