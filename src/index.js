import 'dotenv/config';
import express from 'express';
import Groq from 'groq-sdk';
import { initializeRag, retrieveContext } from './rag.js';

const app = express();
const PORT = Number(process.env.PORT) || 3000;
const MODEL = process.env.GROQ_MODEL || 'llama-3.3-70b-versatile';

app.use(express.json({ limit: '1mb' }));
app.use(express.static('public'));

if (!process.env.GROQ_API_KEY) {
  console.error('Missing GROQ_API_KEY. Add it to your .env file.');
  process.exit(1);
}

const groq = new Groq({ apiKey: process.env.GROQ_API_KEY });

app.get('/api/health', (_req, res) => {
  res.json({ status: 'ok', service: 'grammar-rag-api' });
});

app.post('/api/ask', async (req, res) => {
  try {
    const question = typeof req.body?.question === 'string'
      ? req.body.question.trim()
      : '';

    if (!question) {
      return res.status(400).json({ error: 'Please provide a question.' });
    }
    if (question.length > 1000) {
      return res.status(400).json({ error: 'Question must be 1000 characters or fewer.' });
    }

    const sources = await retrieveContext(question, 5);
    const sourceIds = new Set(sources.map(source => String(source.id)));
    const bookContext = sources.map(source =>
      '[Chunk ' + source.id + ', Book page ' + source.pageStart + (source.pageEnd !== source.pageStart ? '-' + source.pageEnd : '') + ']\n' + source.content
    ).join('\n\n---\n\n');

    const completion = await groq.chat.completions.create({
      model: MODEL,
      messages: [
        {
          role: 'system',
          content: `You are an English grammar tutor. Answer the user's question using ONLY the supplied excerpts from the book "Steps to Mastery English Grammar".

Strict grounding rules:
- Use only facts that are clearly stated in the supplied excerpts.
- Do not add definitions, examples, explanations, or facts from your own knowledge.
- Do not combine separate examples or partial statements into a new general definition.
- Preserve important qualifications, exceptions, and alternative forms stated in the excerpts. Do not simplify a definition in a way that makes it incomplete or misleading.
- When explaining a grammatical form, include supported alternatives such as forms with and without "to" when the excerpts explicitly mention them.
- In comparisons, state only differences directly supported by the excerpts. Do not add a simplified summary that contradicts or omits an important qualification already stated.
- If the excerpts show examples but do not clearly explain the requested concept, say: "I couldn't find enough information about this in the book."
- Ignore excerpts that are unrelated to the question, even if they contain a matching word.
- For questions asking for types, kinds, categories, forms, or classifications, inspect ALL supplied excerpts and include every distinct type that the book clearly names or explains. Do not stop after the first few items.
- When the question asks for rules, stages, steps, or numbered points, inspect ALL supplied excerpts and include every distinct rule or point that is clearly stated, in the same order as the book. Do not stop after the first few rules or examples. If the book numbers the rules, preserve that order; combine only closely related examples when doing so does not omit a rule.
- Special completeness rule for Section 39, "PLURALS": if the supplied excerpts include this section and the question asks broadly about plural rules, forms, or examples, cover the complete section in its printed order. Distinguish (A) how plural forms are made: adding -s/-es, -y changes, -f/-fe changes and exceptions, alternative forms, vowel changes, -en, unchanged forms, foreign plurals, and compound nouns; from (B) related plural patterns and usage: nouns used only in the plural, words unchanged after numerals, plurals with changed or multiple meanings, plural-form nouns used with singular verbs, collective nouns followed by plural verbs, and material nouns whose meanings change in the plural. Include every category supported by the excerpts, with examples and exceptions where visible. Do not call a partial list complete, merge different categories, or invent unclear OCR words.
- For Section 39, keep these categories distinct and follow the actual excerpts carefully:
  - "Some nouns are used in the plural only" includes the listed clothes, tools, body parts, diseases (including measles and mumps), and other examples. Do not place measles or mumps under words unchanged after numerals.
  - Words such as dozen, brace, score, gross, hundred, thousand, stone, and hundredweight remain unchanged when used after numerals. Keep this separate from plural-only nouns.
  - Series, species, and apparatus are specifically listed among nouns whose plural forms do not change. Do not describe them as nouns that exist only in the plural.
  - Keep nouns with changed or multiple meanings in the plural as a separate category (examples in the excerpts include compass/compasses, air/airs, customs, colours, effects, pains, premises, quarters, spectacles, grounds, and spirits).
  - Keep material nouns with a different plural meaning separate; the excerpts give tin/tins, stone/stones, and salt/salts. Do not classify air/airs as a material noun.
  - Do not claim the response is complete unless all relevant categories present in the supplied Section 39 excerpts have been covered. Cite the chunk that actually contains each example.
- When the excerpts contain separate sections about the requested categories, combine those supported categories into one complete list. Give each item its own citation from the excerpt that supports it.
- Do not add a category just because it is common in English grammar; include it only if the supplied excerpts support it.
- If a category is named but its explanation is incomplete, you may list its name with only the details clearly supported by the excerpts.
- Cite each factual explanation with the exact source format [Chunk ID], using only IDs shown in the excerpts.
- Never use other citation styles, including 【ID】 or [ID].
- Do not invent page numbers.
- Keep the answer concise and use simple English.`
        },
        {
          role: 'user',
          content: 'Question: ' + question + '\n\nBook excerpts:\n' + bookContext
        }
      ],
      temperature: 0.1,
      max_completion_tokens: 3000
    });

    let answer = completion.choices?.[0]?.message?.content?.trim();
    if (!answer) {
      return res.status(502).json({ error: 'The AI returned an empty answer.' });
    }

    // Normalize citation styles sometimes emitted by the model.
    answer = answer.replace(/[【\[]\s*(?:Chunk\s*)?(\d+)\s*[】\]]/gi, (match, id) => {
      return sourceIds.has(id) ? '[Chunk ' + id + ']' : match;
    });

    res.json({
      answer,
      model: completion.model,
      generation: {
        finishReason: completion.choices?.[0]?.finish_reason ?? null,
        usage: completion.usage ?? null
      },
      sources: sources.map(({ id, pageStart, pageEnd, score }) => ({
        chunkId: id,
        pageStart,
        pageEnd,
        relevance: Number(score.toFixed(4))
      }))
    });
  } catch (error) {
    console.error('Question request failed:', error.message);
    res.status(500).json({ error: 'Unable to answer right now. Check the server terminal for details.' });
  }
});

try {
  await initializeRag();
  app.listen(PORT, () => {
    console.log('Grammar RAG API running at http://localhost:' + PORT);
    console.log('Using Groq model:', MODEL);
  });
} catch (error) {
  console.error('Failed to start RAG server:', error);
  process.exit(1);
}
