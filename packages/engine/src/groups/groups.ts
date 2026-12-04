/**
 * Data groups for multigroup analysis. Every group is a subset of the dataset's rows and is
 * estimated on its own; missing values are treated within each group (mean replacement uses the
 * group means, casewise deletion drops the group's incomplete cases).
 */
import type { DataSource, MissingTreatment } from '../data/prepare';
import type { ModelSpec } from '../model/model';
import type { PlsAlgorithmSettings } from '../pls/core';
import { runPlsAlgorithm, type PlsRun } from '../pls/pipeline';

export interface GroupDef {
  name: string;
  /** Original (0-based) rows of the dataset that belong to the group. */
  rows: ArrayLike<number>;
}

export interface GroupsInput {
  data: DataSource;
  model: ModelSpec;
  settings: PlsAlgorithmSettings;
  missing: MissingTreatment;
  consistent?: boolean;
  groups: GroupDef[];
}

export interface GroupRun {
  name: string;
  run: PlsRun;
}

/** Data source restricted to the given rows, in their order. */
export function subsetSource(source: DataSource, rows: ArrayLike<number>): DataSource {
  return { names: source.names, columns: source.columns.map((c) => Float64Array.from(rows, (i) => c[i])) };
}

/** Every unordered pair (i < j) of k groups, in list order. */
export function groupPairs(k: number): [number, number][] {
  const out: [number, number][] = [];
  for (let i = 0; i < k; i++) for (let j = i + 1; j < k; j++) out.push([i, j]);
  return out;
}

/** Number of rows two groups share. */
export function sharedRows(a: GroupDef, b: GroupDef): number {
  const s = new Set(Array.from(a.rows));
  let k = 0;
  for (let i = 0; i < b.rows.length; i++) if (s.has(b.rows[i])) k++;
  return k;
}

/** Seed of the random streams of group g (bootstrap MGA): independent streams per group. */
export const groupSeed = (seed: number, g: number): number => seed + g;

/** Estimate the model in every group (same settings). */
export function runGroups(input: GroupsInput): GroupRun[] {
  if (input.groups.length < 2) throw new Error('Select at least two groups.');
  const names = new Set<string>();
  return input.groups.map((g) => {
    if (names.has(g.name)) throw new Error(`Group "${g.name}" is selected twice.`);
    names.add(g.name);
    if (g.rows.length < 3) throw new Error(`Group "${g.name}" has only ${g.rows.length} case(s).`);
    try {
      const run = runPlsAlgorithm({ data: subsetSource(input.data, g.rows), model: input.model, settings: input.settings, missing: input.missing, consistent: input.consistent });
      return { name: g.name, run };
    } catch (e) {
      throw new Error(`Group "${g.name}": ${e instanceof Error ? e.message : String(e)}`);
    }
  });
}

/** Warnings about groups that share cases. */
export function groupWarnings(groups: GroupDef[]): string[] {
  return groupPairs(groups.length).flatMap(([a, b]) => {
    const k = sharedRows(groups[a], groups[b]);
    return k ? [`Groups "${groups[a].name}" and "${groups[b].name}" share ${k} case(s); the group comparisons assume independent groups.`] : [];
  });
}
