/**
 * lib/queries.ts - Criteria as text, and the aggregate query each set implies
 *
 * Unchanged logic, moved out of the panel that used to hold it.
 */

import type { CriteriaTriple } from './types';

/** One criterion in the words the coloured field shows: `a independent of b, given c`. */
export function critText(t: CriteriaTriple): string {
  return `${t.a} independent of ${t.b}${t.c ? `, given ${t.c}` : ''}`;
}

export function formatCriteriaList(items: CriteriaTriple[]): string {
  if (!items.length) return '';
  return items
    .map((t) => (t.c ? `"${t.a}" independent of "${t.b}", given "${t.c}"` : `"${t.a}" independent of "${t.b}"`))
    .join(' ; ');
}

export function criteriaSetToText(criteria: CriteriaTriple[]): string {
  if (!criteria || criteria.length === 0) return 'No criteria defined.';
  const lines = criteria.map((t) => {
    const a = (t.a || '').trim();
    const b = (t.b || '').trim();
    const c = (t.c || '').trim();
    if (a && b && c) return `${a} independent of ${b}, given ${c}`;
    if (a && b) return `${a} independent of ${b}`;
    return '(incomplete criterion)';
  });
  return lines.join('; ');
}

/**
 * Builds an aggregate SQL query for a fairness criterion "a independent of b, given c".
 *  - a (first attribute)  -> the protected attribute; the query groups its results BY this
 *  - b (second attribute) -> the score column being aggregated (e.g. decile_score)
 *  - c -> the admissible/given attribute conditioned on (inner grouping); optional
 * Results are reported by protected group (and, when present, averaged over the admissible group).
 * The aggregate function (AVG / MEDIAN) is chosen per query and adjusts dynamically.
 */
export function buildAggregateQuery(
  criterion: CriteriaTriple | undefined,
  agg: 'average' | 'median',
  table: string
): string {
  const prot = (criterion?.a || '').trim();    // protected -> results grouped BY this
  const score = (criterion?.b || '').trim();   // aggregated score
  const adm = (criterion?.c || '').trim();     // admissible/given -> inner conditioning
  if (!prot || !score) {
    return ''; // no criterion yet -- the query panel renders a plain-text placeholder
  }
  const fn = agg === 'average' ? 'AVG' : 'MEDIAN';
  const alias = `${agg === 'average' ? 'avg' : 'med'}_${score}`;
  if (adm) {
    return (
      `SELECT ${prot}, ${fn}(${alias})\n` +
      `FROM (SELECT ${prot}, ${adm},\n` +
      // The alias has a line of its own: it is the longest line, and the longest line sets the text size.
      `  ${fn}(${score})\n` +
      `    AS ${alias}\n` +
      `  FROM ${table}\n` +
      `  GROUP BY ${prot}, ${adm}) t\n` +
      `GROUP BY ${prot};`
    );
  }
  return (
    `SELECT ${prot}, ${fn}(${score}) AS ${alias}\n` +
    `FROM ${table}\n` +
    `GROUP BY ${prot};`
  );
}

/**
 * Plain-language description of what an aggregate query does (shown on hover over the SQL).
 * Mirrors buildAggregateQuery: aggregate the second attribute, grouped by the first, given c.
 */
export function buildQueryDescription(
  criterion: CriteriaTriple | undefined,
  agg: 'average' | 'median'
): string {
  const prot = (criterion?.a || '').trim();
  const score = (criterion?.b || '').trim();
  const adm = (criterion?.c || '').trim();
  if (!prot || !score) return '';
  const word = agg === 'average' ? 'average' : 'median';
  if (adm) {
    return (
      `For each combination of "${prot}" and "${adm}", the query computes the ${word} of "${score}". ` +
      `It then takes the ${word} of those values across "${adm}" within each "${prot}" group, giving one ` +
      `${word} "${score}" per protected group "${prot}" — i.e. how "${score}" varies with "${prot}", ` +
      `conditioned on the admissible attribute "${adm}".`
    );
  }
  return (
    `For each value of the protected attribute "${prot}", the query computes the ${word} of "${score}" — ` +
    `one ${word} "${score}" per "${prot}" group.`
  );
}
