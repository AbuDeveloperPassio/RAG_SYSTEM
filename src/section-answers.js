const section35TenVerbs = [
  [444, 'break down', 'analyse a total'],
  [445, 'break into', 'enter forcibly'],
  [446, 'break in', 'interrupt'],
  [446, 'break off', 'bring to an end'],
  [446, 'break away', 'separate'],
  [446, 'break up', 'disperse'],
  [446, 'break out', 'begin (of evils like wars, troubles, and diseases)'],
  [447, 'bear out', 'confirm'],
  [448, 'carry out', 'put into practice'],
  [459, 'look up', 'look for or search for']
];

export function buildSection35TenVerbAnswer(sources) {
  const sourceIds = new Set(sources.map(source => Number(source.id)));
  if (section35TenVerbs.some(([id]) => !sourceIds.has(id))) return null;

  return [
    'Here are 10 distinct phrasal verbs and meanings listed in Section 35:',
    '',
    ...section35TenVerbs.map(([id, verb, meaning], index) =>
      `${index + 1}. **${verb}** — ${meaning}. [Chunk ${id}]`
    )
  ].join('\n');
}

export function buildSection35OverviewAnswer(sources) {
  const sourceIds = new Set(sources.map(source => Number(source.id)));
  if (![446, 447].every(id => sourceIds.has(id))) return null;

  return [
    'Section 35 explains how prepositions and adverbs are used after certain verbs to give them different meanings. [Chunk 446]',
    '',
    '- A **preposition** is closely connected with the noun or pronoun that follows it. The book gives “He looked into the matter” as an example. [Chunk 446]',
    '- An **adverb** is closely connected with the verb. It can go immediately after the verb or at the end of the phrase. [Chunk 447]',
    '- If the object is a pronoun, the adverb is placed after it. The book contrasts “I could not make out the man” with “I could not make the man out,” then gives “Look it up” and “I could not make him out.” [Chunk 447]',
    '',
    'The section then gives a list of commonly used phrasal verbs with examples. [Chunk 444]'
  ].join('\n');
}
